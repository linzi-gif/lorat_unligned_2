from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_


@dataclass(frozen=True)
class EntityStructureGuidedRefinerConfig:
    pair_temperature: float = 0.3
    node_support_sigma: float = 1.5
    entity_support_weight: float = 0.6
    node_support_weight: float = 0.4
    eval_use_hard_selection: bool = True


class EntityStructureGuidedFeatureRefiner(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        graph_hidden_dim: int,
        config: EntityStructureGuidedRefinerConfig | None = None,
    ):
        super().__init__()
        self.config = config or EntityStructureGuidedRefinerConfig()
        self.eps = 1e-6

        gate_hidden_dim = max(embed_dim // 4, 32)

        self.visible_entity_proj = nn.Linear(embed_dim + graph_hidden_dim, embed_dim)
        self.infrared_entity_proj = nn.Linear(embed_dim + graph_hidden_dim, embed_dim)
        self.entity_context_fuse = nn.Sequential(
            nn.LayerNorm(embed_dim * 4),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

        self.visible_node_fuse = nn.Sequential(
            nn.Linear(graph_hidden_dim * 2 + 1, graph_hidden_dim),
            nn.GELU(),
            nn.Linear(graph_hidden_dim, graph_hidden_dim),
        )
        self.infrared_node_fuse = nn.Sequential(
            nn.Linear(graph_hidden_dim * 2 + 1, graph_hidden_dim),
            nn.GELU(),
            nn.Linear(graph_hidden_dim, graph_hidden_dim),
        )
        self.visible_node_norm = nn.LayerNorm(graph_hidden_dim)
        self.infrared_node_norm = nn.LayerNorm(graph_hidden_dim)

        self.patch_context_proj = nn.Linear(graph_hidden_dim, embed_dim)

        self.visible_gate = nn.Sequential(
            nn.Linear(2, gate_hidden_dim),
            nn.GELU(),
            nn.Linear(gate_hidden_dim, 1),
        )
        self.infrared_gate = nn.Sequential(
            nn.Linear(2, gate_hidden_dim),
            nn.GELU(),
            nn.Linear(gate_hidden_dim, 1),
        )

        self.visible_refine_norm = nn.LayerNorm(embed_dim * 2)
        self.infrared_refine_norm = nn.LayerNorm(embed_dim * 2)
        self.visible_refine_in = nn.Linear(embed_dim * 2, embed_dim)
        self.infrared_refine_in = nn.Linear(embed_dim * 2, embed_dim)
        self.visible_refine_context = nn.Linear(embed_dim, embed_dim * 2)
        self.infrared_refine_context = nn.Linear(embed_dim, embed_dim * 2)
        self.visible_refine_out = nn.Linear(embed_dim, embed_dim)
        self.infrared_refine_out = nn.Linear(embed_dim, embed_dim)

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

        # Start from an identity refinement path so the original predictor remains stable.
        nn.init.zeros_(self.visible_refine_context.weight)
        nn.init.zeros_(self.visible_refine_context.bias)
        nn.init.zeros_(self.infrared_refine_context.weight)
        nn.init.zeros_(self.infrared_refine_context.bias)
        nn.init.zeros_(self.visible_refine_out.weight)
        nn.init.zeros_(self.visible_refine_out.bias)
        nn.init.zeros_(self.infrared_refine_out.weight)
        nn.init.zeros_(self.infrared_refine_out.bias)

        # Start from a conservative refinement gate.
        nn.init.zeros_(self.visible_gate[-1].weight)
        nn.init.constant_(self.visible_gate[-1].bias, math.log(0.1 / 0.9))
        nn.init.zeros_(self.infrared_gate[-1].weight)
        nn.init.constant_(self.infrared_gate[-1].bias, math.log(0.1 / 0.9))

    def forward(
        self,
        x_feat_v: torch.Tensor,
        x_feat_i: torch.Tensor,
        visible_entities: Dict[str, torch.Tensor],
        infrared_entities: Dict[str, torch.Tensor],
        visible_geometry: Dict[str, torch.Tensor],
        infrared_geometry: Dict[str, torch.Tensor],
        cross_modal_matching: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        pair_weights = self._compute_pair_weights(cross_modal_matching["entity_match_scores"])
        visible_entity_weights = pair_weights.sum(dim=2)
        infrared_entity_weights = pair_weights.sum(dim=1)

        visible_entity_support = torch.einsum("bu,bun->bn", visible_entity_weights, visible_entities["entity_masks_flat"])
        infrared_entity_support = torch.einsum("bv,bvn->bn", infrared_entity_weights, infrared_entities["entity_masks_flat"])

        visible_node_states, infrared_node_states, visible_node_confidence, infrared_node_confidence = self._align_cross_modal_nodes(
            pair_weights,
            cross_modal_matching["node_match_matrix"],
            visible_geometry["node_features"],
            infrared_geometry["node_features"],
        )

        visible_node_support, visible_patch_context = self._build_patch_context(
            patch_coords=visible_entities["patch_coords"],
            node_coords=visible_geometry["node_patch_coords"],
            node_states=visible_node_states,
            entity_weights=visible_entity_weights,
            node_confidence=visible_node_confidence,
        )
        infrared_node_support, infrared_patch_context = self._build_patch_context(
            patch_coords=infrared_entities["patch_coords"],
            node_coords=infrared_geometry["node_patch_coords"],
            node_states=infrared_node_states,
            entity_weights=infrared_entity_weights,
            node_confidence=infrared_node_confidence,
        )

        entity_context = self._build_entity_context(
            visible_entities["entity_prototypes"],
            infrared_entities["entity_prototypes"],
            visible_geometry["graph_features"],
            infrared_geometry["graph_features"],
            visible_entity_weights,
            infrared_entity_weights,
        )

        visible_patch_context = self.patch_context_proj(visible_patch_context)
        infrared_patch_context = self.patch_context_proj(infrared_patch_context)

        visible_gate = torch.sigmoid(
            self.visible_gate(torch.stack([visible_entity_support, visible_node_support], dim=-1))
        )
        infrared_gate = torch.sigmoid(
            self.infrared_gate(torch.stack([infrared_entity_support, infrared_node_support], dim=-1))
        )

        visible_delta = self._apply_conditioned_refinement(
            x_feat_v,
            visible_patch_context,
            entity_context,
            self.visible_refine_norm,
            self.visible_refine_in,
            self.visible_refine_context,
            self.visible_refine_out,
        )
        infrared_delta = self._apply_conditioned_refinement(
            x_feat_i,
            infrared_patch_context,
            entity_context,
            self.infrared_refine_norm,
            self.infrared_refine_in,
            self.infrared_refine_context,
            self.infrared_refine_out,
        )

        x_feat_v_refined = x_feat_v + visible_gate * visible_delta
        x_feat_i_refined = x_feat_i + infrared_gate * infrared_delta

        refinement_outputs = {
            # These are used only for detached debug metrics in the criterion.
            "pair_weights": pair_weights.detach(),
            "visible_refine_gate": visible_gate.squeeze(-1).detach(),
            "infrared_refine_gate": infrared_gate.squeeze(-1).detach(),
        }
        return x_feat_v_refined, x_feat_i_refined, refinement_outputs

    def _compute_pair_weights(self, entity_match_scores: torch.Tensor) -> torch.Tensor:
        batch_size, visible_entity_count, infrared_entity_count = entity_match_scores.shape
        flat_scores = entity_match_scores.view(batch_size, -1)

        if self.training or not self.config.eval_use_hard_selection:
            flat_weights = torch.softmax(flat_scores / self.config.pair_temperature, dim=-1)
        else:
            best_indices = flat_scores.argmax(dim=-1, keepdim=True)
            flat_weights = torch.zeros_like(flat_scores)
            flat_weights.scatter_(1, best_indices, flat_weights.new_ones((batch_size, 1)))

        return flat_weights.view(batch_size, visible_entity_count, infrared_entity_count)

    @staticmethod
    def _apply_conditioned_refinement(
        x_feat: torch.Tensor,
        patch_context: torch.Tensor,
        entity_context: torch.Tensor,
        refine_norm: nn.LayerNorm,
        refine_in: nn.Linear,
        refine_context: nn.Linear,
        refine_out: nn.Linear,
    ) -> torch.Tensor:
        refine_input = torch.cat([x_feat, patch_context], dim=-1)
        hidden = refine_in(refine_norm(refine_input))

        # Treat the entity context as sample-level conditioning instead of
        # concatenating the same token to every patch before the large matmul.
        scale, shift = refine_context(entity_context).chunk(2, dim=-1)
        hidden = hidden * (1. + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return refine_out(F.gelu(hidden))

    def _align_cross_modal_nodes(
        self,
        pair_weights: torch.Tensor,
        node_match_matrix: torch.Tensor,
        visible_node_features: torch.Tensor,
        infrared_node_features: torch.Tensor,
    ):
        visible_pair_mass = pair_weights.sum(dim=2).clamp_min(self.eps)
        infrared_pair_mass = pair_weights.sum(dim=1).clamp_min(self.eps)

        visible_node_confidence = (
            (node_match_matrix.sum(dim=-1) * pair_weights.unsqueeze(-1)).sum(dim=2)
            / visible_pair_mass.unsqueeze(-1)
        )
        infrared_node_confidence = (
            (node_match_matrix.sum(dim=-2) * pair_weights.unsqueeze(-1)).sum(dim=1)
            / infrared_pair_mass.unsqueeze(-1)
        )

        aligned_infrared_for_visible = torch.einsum("buvpq,bvqd->buvpd", node_match_matrix, infrared_node_features)
        aligned_visible_for_infrared = torch.einsum("buvpq,bupd->buvqd", node_match_matrix, visible_node_features)

        visible_aligned = (
            aligned_infrared_for_visible * pair_weights.unsqueeze(-1).unsqueeze(-1)
        ).sum(dim=2) / visible_pair_mass.unsqueeze(-1).unsqueeze(-1)
        infrared_aligned = (
            aligned_visible_for_infrared * pair_weights.unsqueeze(-1).unsqueeze(-1)
        ).sum(dim=1) / infrared_pair_mass.unsqueeze(-1).unsqueeze(-1)

        visible_delta = self.visible_node_fuse(
            torch.cat([visible_node_features, visible_aligned, visible_node_confidence.unsqueeze(-1)], dim=-1)
        )
        infrared_delta = self.infrared_node_fuse(
            torch.cat([infrared_node_features, infrared_aligned, infrared_node_confidence.unsqueeze(-1)], dim=-1)
        )

        visible_nodes = self.visible_node_norm(visible_node_features + visible_delta)
        infrared_nodes = self.infrared_node_norm(infrared_node_features + infrared_delta)
        return visible_nodes, infrared_nodes, visible_node_confidence, infrared_node_confidence

    def _build_patch_context(
        self,
        patch_coords: torch.Tensor,
        node_coords: torch.Tensor,
        node_states: torch.Tensor,
        entity_weights: torch.Tensor,
        node_confidence: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        node_weights = entity_weights.unsqueeze(-1) * node_confidence
        total_node_weight = node_weights.sum(dim=(1, 2), keepdim=False).clamp_min(self.eps)

        distance_sq = (
            patch_coords.unsqueeze(1).unsqueeze(1) - node_coords.unsqueeze(3)
        ).pow(2).sum(dim=-1)
        gaussian = torch.exp(-distance_sq / (2. * (self.config.node_support_sigma ** 2) + self.eps))
        weighted_support = node_weights.unsqueeze(-1) * gaussian

        support = weighted_support.sum(dim=(1, 2)) / total_node_weight.unsqueeze(-1)

        patch_weight = weighted_support.sum(dim=(1, 2)).unsqueeze(-1).clamp_min(self.eps)
        patch_context = (
            weighted_support.unsqueeze(-1) * node_states.unsqueeze(3)
        ).sum(dim=(1, 2)) / patch_weight
        return support, patch_context

    def _build_entity_context(
        self,
        visible_entity_prototypes: torch.Tensor,
        infrared_entity_prototypes: torch.Tensor,
        visible_graph_features: torch.Tensor,
        infrared_graph_features: torch.Tensor,
        visible_entity_weights: torch.Tensor,
        infrared_entity_weights: torch.Tensor,
    ) -> torch.Tensor:
        visible_entity_tokens = self.visible_entity_proj(
            torch.cat([visible_entity_prototypes, visible_graph_features], dim=-1)
        )
        infrared_entity_tokens = self.infrared_entity_proj(
            torch.cat([infrared_entity_prototypes, infrared_graph_features], dim=-1)
        )

        visible_context = torch.einsum("bu,buc->bc", visible_entity_weights, visible_entity_tokens)
        infrared_context = torch.einsum("bv,bvc->bc", infrared_entity_weights, infrared_entity_tokens)

        return self.entity_context_fuse(
            torch.cat(
                [
                    visible_context,
                    infrared_context,
                    torch.abs(visible_context - infrared_context),
                    visible_context * infrared_context,
                ],
                dim=-1,
            )
        )
