from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_


@dataclass(frozen=True)
class EntityGeometryMiningConfig:
    num_nodes: int = 8
    content_score_membership_weight: float = 0.45
    content_score_response_weight: float = 0.35
    content_score_peak_weight: float = 0.20
    greedy_suppression_sigma: float = 0.35
    node_feature_dim: int = 128
    graph_hidden_dim: int = 128
    num_graph_layers: int = 2


class _EdgeAwareGraphLayer(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int):
        super().__init__()
        self.message_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.attention_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, node_states: torch.Tensor, edge_features: torch.Tensor, edge_mask: torch.Tensor) -> torch.Tensor:
        num_nodes = node_states.shape[1]
        receiver = node_states.unsqueeze(2).expand(-1, -1, num_nodes, -1)
        sender = node_states.unsqueeze(1).expand(-1, num_nodes, -1, -1)
        pair_features = torch.cat([receiver, sender, edge_features], dim=-1)

        attention_logits = self.attention_mlp(pair_features).squeeze(-1)
        attention_logits = attention_logits.masked_fill(~edge_mask, -1e4)
        attention = torch.softmax(attention_logits, dim=-1)

        messages = self.message_mlp(pair_features)
        aggregated = (attention.unsqueeze(-1) * messages).sum(dim=2)
        return self.norm(node_states + aggregated)


class EntityGeometryMiningModule(nn.Module):
    def __init__(self, embed_dim: int, config: EntityGeometryMiningConfig | None = None):
        super().__init__()
        self.config = config or EntityGeometryMiningConfig()
        self.eps = 1e-6

        edge_dim = 5
        self.feature_proj = nn.Linear(embed_dim, self.config.node_feature_dim)
        self.node_encoder = nn.Sequential(
            nn.LayerNorm(self.config.node_feature_dim + 3),
            nn.Linear(self.config.node_feature_dim + 3, self.config.graph_hidden_dim),
            nn.GELU(),
            nn.Linear(self.config.graph_hidden_dim, self.config.graph_hidden_dim),
        )
        self.graph_layers = nn.ModuleList(
            [_EdgeAwareGraphLayer(self.config.graph_hidden_dim, edge_dim) for _ in range(self.config.num_graph_layers)]
        )
        self.pool_mlp = nn.Sequential(
            nn.Linear(self.config.graph_hidden_dim + 1, self.config.graph_hidden_dim // 2),
            nn.GELU(),
            nn.Linear(self.config.graph_hidden_dim // 2, 1),
        )
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                trunc_normal_(module.weight, std=.02)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.bias, 0.)
                nn.init.constant_(module.weight, 1.0)

    def forward(self, entity_outputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        patch_features = entity_outputs["patch_features"]
        patch_coords = entity_outputs["patch_coords"]
        entity_masks = entity_outputs["entity_masks_flat"]
        entity_centers = entity_outputs["entity_centers"]
        response_map = entity_outputs["response_map"].view(patch_features.shape[0], -1)
        peak_score_map = entity_outputs["peak_score_map"].view(patch_features.shape[0], -1)

        normalized_coords, entity_scales = self._normalize_entity_coords(entity_masks, patch_coords, entity_centers)
        content_scores = self._compute_content_scores(entity_masks, response_map, peak_score_map)
        node_indices, node_content_scores = self._select_structure_nodes(content_scores, normalized_coords)

        selected_patch_features = self._gather_nodes(patch_features.unsqueeze(1).expand(-1, entity_masks.shape[1], -1, -1), node_indices)
        selected_patch_coords = self._gather_nodes(patch_coords.unsqueeze(1).expand(-1, entity_masks.shape[1], -1, -1), node_indices)
        selected_normalized_coords = self._gather_nodes(normalized_coords, node_indices)
        selected_membership = self._gather_nodes(entity_masks.unsqueeze(-1), node_indices).squeeze(-1)

        projected_features = self.feature_proj(selected_patch_features)
        node_inputs = torch.cat([projected_features, selected_normalized_coords, selected_membership.unsqueeze(-1)], dim=-1)

        batch_size, num_entities, num_nodes, _ = node_inputs.shape
        node_states = self.node_encoder(node_inputs.view(batch_size * num_entities, num_nodes, -1))
        edge_features, edge_mask = self._build_fully_connected_edges(selected_normalized_coords.view(batch_size * num_entities, num_nodes, 2))

        for layer in self.graph_layers:
            node_states = layer(node_states, edge_features, edge_mask)

        node_states = node_states.view(batch_size, num_entities, num_nodes, -1)
        edge_features = edge_features.view(batch_size, num_entities, num_nodes, num_nodes, -1)
        edge_mask = edge_mask.view(batch_size, num_entities, num_nodes, num_nodes)

        pool_inputs = torch.cat([node_states, node_content_scores.unsqueeze(-1)], dim=-1)
        pool_logits = self.pool_mlp(pool_inputs).squeeze(-1)
        pool_weights = torch.softmax(pool_logits, dim=-1)
        graph_features = (pool_weights.unsqueeze(-1) * node_states).sum(dim=2)

        return {
            "node_indices": node_indices,
            "node_content_scores": node_content_scores,
            "node_membership": selected_membership,
            "node_patch_coords": selected_patch_coords,
            "node_coords_normalized": selected_normalized_coords,
            "node_features": node_states,
            "node_features_input": projected_features,
            "edge_features": edge_features,
            "edge_mask": edge_mask,
            "graph_features": graph_features,
            "entity_scales": entity_scales,
            "entity_centers": entity_centers,
            "entity_scores": entity_outputs["entity_scores"],
        }

    def _compute_content_scores(
        self,
        entity_masks: torch.Tensor,
        response_map: torch.Tensor,
        peak_score_map: torch.Tensor,
    ) -> torch.Tensor:
        response = response_map.unsqueeze(1).expand_as(entity_masks)
        peak = peak_score_map.unsqueeze(1).expand_as(entity_masks)
        content_score = (
            self.config.content_score_membership_weight * entity_masks
            + self.config.content_score_response_weight * response
            + self.config.content_score_peak_weight * peak
        )
        return content_score * entity_masks

    def _normalize_entity_coords(
        self,
        entity_masks: torch.Tensor,
        patch_coords: torch.Tensor,
        entity_centers: torch.Tensor,
    ):
        centered = patch_coords.unsqueeze(1) - entity_centers.unsqueeze(2)
        weight = entity_masks.unsqueeze(-1)
        variance = (weight * centered.pow(2)).sum(dim=2) / weight.sum(dim=2).clamp_min(self.eps)
        scales = (2. * torch.sqrt(variance + self.eps)).clamp_min(self.eps)
        normalized_coords = centered / scales.unsqueeze(2)
        return normalized_coords, scales

    def _select_structure_nodes(self, content_scores: torch.Tensor, normalized_coords: torch.Tensor):
        batch_size, num_entities, num_patches = content_scores.shape
        flat_scores = content_scores.view(batch_size * num_entities, num_patches)
        flat_coords = normalized_coords.view(batch_size * num_entities, num_patches, 2)

        working_scores = flat_scores.clone()
        selected_indices = []
        selected_scores = []
        sigma2 = self.config.greedy_suppression_sigma ** 2

        for _ in range(self.config.num_nodes):
            current_scores, current_indices = working_scores.max(dim=1)
            selected_indices.append(current_indices)
            selected_scores.append(current_scores)

            selected_coords = torch.gather(
                flat_coords,
                1,
                current_indices.view(batch_size * num_entities, 1, 1).expand(-1, -1, 2),
            ).squeeze(1)
            dist2 = ((flat_coords - selected_coords.unsqueeze(1)) ** 2).sum(dim=-1)
            suppress = 1. - torch.exp(-dist2 / (2. * sigma2 + self.eps))
            working_scores = working_scores * suppress
            working_scores.scatter_(
                1,
                current_indices.unsqueeze(1),
                working_scores.new_full((working_scores.shape[0], 1), -1.),
            )

        return (
            torch.stack(selected_indices, dim=1).view(batch_size, num_entities, self.config.num_nodes),
            torch.stack(selected_scores, dim=1).view(batch_size, num_entities, self.config.num_nodes),
        )

    def _build_fully_connected_edges(self, normalized_coords: torch.Tensor):
        num_nodes = normalized_coords.shape[1]
        receiver = normalized_coords.unsqueeze(2).expand(-1, -1, num_nodes, -1)
        sender = normalized_coords.unsqueeze(1).expand(-1, num_nodes, -1, -1)
        delta = sender - receiver
        delta_x = delta[..., 0]
        delta_y = delta[..., 1]
        distance = torch.sqrt(delta_x.pow(2) + delta_y.pow(2) + self.eps)
        theta = torch.atan2(delta_y, delta_x)
        edge_features = torch.stack([delta_x, delta_y, distance, torch.sin(theta), torch.cos(theta)], dim=-1)

        diagonal = torch.eye(num_nodes, dtype=torch.bool, device=normalized_coords.device)
        edge_mask = (~diagonal).unsqueeze(0).expand(normalized_coords.shape[0], -1, -1)
        edge_features = edge_features * edge_mask.unsqueeze(-1)
        return edge_features, edge_mask

    @staticmethod
    def _gather_nodes(source: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        gather_index = indices.unsqueeze(-1).expand(*indices.shape, source.shape[-1])
        return torch.gather(source, 2, gather_index)


class ReservedEntityGeometryMiningInterface(EntityGeometryMiningModule):
    pass
