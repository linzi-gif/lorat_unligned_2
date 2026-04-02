from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_


@dataclass(frozen=True)
class CrossModalEntityMatchingConfig:
    sinkhorn_iterations: int = 8
    dustbin_logit: float = 0.0
    node_similarity_weight: float = 0.70
    node_position_penalty: float = 0.20
    node_confidence_weight: float = 0.10
    global_score_weight: float = 0.40
    node_score_weight: float = 0.35
    edge_score_weight: float = 0.25


class CrossModalEntityMatchingModule(nn.Module):
    def __init__(self, hidden_dim: int, config: CrossModalEntityMatchingConfig | None = None):
        super().__init__()
        self.config = config or CrossModalEntityMatchingConfig()
        self.eps = 1e-6

        self.node_proj = nn.Linear(hidden_dim, hidden_dim)
        self.graph_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dustbin_logit = nn.Parameter(torch.tensor(self.config.dustbin_logit, dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                trunc_normal_(module.weight, std=.02)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.)

    def forward(
        self,
        visible_geometry: Dict[str, torch.Tensor],
        infrared_geometry: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        visible_nodes = F.normalize(self.node_proj(visible_geometry["node_features"]), dim=-1)
        infrared_nodes = F.normalize(self.node_proj(infrared_geometry["node_features"]), dim=-1)
        visible_graph = F.normalize(self.graph_proj(visible_geometry["graph_features"]), dim=-1)
        infrared_graph = F.normalize(self.graph_proj(infrared_geometry["graph_features"]), dim=-1)

        visible_coords = visible_geometry["node_coords_normalized"]
        infrared_coords = infrared_geometry["node_coords_normalized"]
        visible_conf = visible_geometry["node_content_scores"]
        infrared_conf = infrared_geometry["node_content_scores"]

        node_similarity = self._compute_node_similarity(
            visible_nodes,
            infrared_nodes,
            visible_coords,
            infrared_coords,
            visible_conf,
            infrared_conf,
        )
        node_match_matrix = self._partial_match(node_similarity)
        node_match_score = self._compute_node_match_score(node_match_matrix, node_similarity)

        global_similarity = torch.matmul(visible_graph, infrared_graph.transpose(1, 2))
        edge_score = self._compute_edge_score(node_match_matrix, visible_geometry["edge_features"], infrared_geometry["edge_features"])

        entity_match_scores = (
            self.config.global_score_weight * global_similarity
            + self.config.node_score_weight * node_match_score
            + self.config.edge_score_weight * edge_score
        )

        best_pair_flat = entity_match_scores.view(entity_match_scores.shape[0], -1).argmax(dim=-1)
        infrared_entity_count = entity_match_scores.shape[2]
        best_visible_indices = best_pair_flat // infrared_entity_count
        best_infrared_indices = best_pair_flat % infrared_entity_count

        return {
            "visible_node_embeddings": visible_nodes,
            "infrared_node_embeddings": infrared_nodes,
            "visible_graph_embeddings": visible_graph,
            "infrared_graph_embeddings": infrared_graph,
            "pairwise_node_similarity": node_similarity,
            "node_match_matrix": node_match_matrix,
            "global_similarity": global_similarity,
            "node_match_score": node_match_score,
            "edge_score": edge_score,
            "entity_match_scores": entity_match_scores,
            "best_visible_indices": best_visible_indices,
            "best_infrared_indices": best_infrared_indices,
        }

    def _compute_node_similarity(
        self,
        visible_nodes: torch.Tensor,
        infrared_nodes: torch.Tensor,
        visible_coords: torch.Tensor,
        infrared_coords: torch.Tensor,
        visible_conf: torch.Tensor,
        infrared_conf: torch.Tensor,
    ) -> torch.Tensor:
        node_sim = torch.einsum("bupd,bvqd->buvpq", visible_nodes, infrared_nodes)
        coord_dist = torch.abs(
            visible_coords.unsqueeze(2).unsqueeze(4) - infrared_coords.unsqueeze(1).unsqueeze(3)
        ).sum(dim=-1)
        confidence = 0.5 * (
            visible_conf.unsqueeze(2).unsqueeze(4) + infrared_conf.unsqueeze(1).unsqueeze(3)
        )
        return (
            self.config.node_similarity_weight * node_sim
            - self.config.node_position_penalty * coord_dist
            + self.config.node_confidence_weight * confidence
        )

    def _partial_match(self, node_similarity: torch.Tensor) -> torch.Tensor:
        batch_size, visible_entity_count, infrared_entity_count, num_nodes, _ = node_similarity.shape
        pair_batch = batch_size * visible_entity_count * infrared_entity_count
        logits = node_similarity.reshape(pair_batch, num_nodes, num_nodes)

        dustbin = self.dustbin_logit.to(dtype=logits.dtype, device=logits.device)
        expanded = torch.zeros((pair_batch, num_nodes + 1, num_nodes + 1), dtype=logits.dtype, device=logits.device)
        expanded = expanded + dustbin
        expanded[:, :num_nodes, :num_nodes] = logits

        assignment = self._sinkhorn(expanded, self.config.sinkhorn_iterations)
        return assignment[:, :num_nodes, :num_nodes].reshape(batch_size, visible_entity_count, infrared_entity_count, num_nodes, num_nodes)

    def _compute_node_match_score(self, node_match_matrix: torch.Tensor, node_similarity: torch.Tensor) -> torch.Tensor:
        match_mass = node_match_matrix.sum(dim=(-1, -2)).clamp_min(self.eps)
        return (node_match_matrix * node_similarity).sum(dim=(-1, -2)) / match_mass

    def _compute_edge_score(
        self,
        node_match_matrix: torch.Tensor,
        visible_edges: torch.Tensor,
        infrared_edges: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, visible_entity_count, infrared_entity_count, num_nodes, _ = node_match_matrix.shape
        pair_batch = batch_size * visible_entity_count * infrared_entity_count

        match = node_match_matrix.reshape(pair_batch, num_nodes, num_nodes)
        row_normalized_match = match / match.sum(dim=-1, keepdim=True).clamp_min(self.eps)

        visible_edges = visible_edges.unsqueeze(2).expand(-1, -1, infrared_entity_count, -1, -1, -1)
        infrared_edges = infrared_edges.unsqueeze(1).expand(-1, visible_entity_count, -1, -1, -1, -1)
        visible_edges = visible_edges.reshape(pair_batch, num_nodes, num_nodes, -1)
        infrared_edges = infrared_edges.reshape(pair_batch, num_nodes, num_nodes, -1)

        visible_distance = visible_edges[..., 2]
        infrared_distance = infrared_edges[..., 2]
        aligned_distance = row_normalized_match @ infrared_distance @ row_normalized_match.transpose(1, 2)
        distance_score = torch.exp(-(visible_distance - aligned_distance).abs())

        visible_sin = visible_edges[..., 3]
        visible_cos = visible_edges[..., 4]
        infrared_sin = infrared_edges[..., 3]
        infrared_cos = infrared_edges[..., 4]
        aligned_sin = row_normalized_match @ infrared_sin @ row_normalized_match.transpose(1, 2)
        aligned_cos = row_normalized_match @ infrared_cos @ row_normalized_match.transpose(1, 2)
        angle_score = ((visible_sin * aligned_sin + visible_cos * aligned_cos).clamp(-1., 1.) + 1.) * 0.5

        off_diagonal = (~torch.eye(num_nodes, dtype=torch.bool, device=node_match_matrix.device)).unsqueeze(0)
        edge_score = (distance_score * angle_score).masked_select(off_diagonal).view(pair_batch, -1).mean(dim=-1)
        edge_score = edge_score * (match.sum(dim=(-1, -2)) / max(num_nodes, 1))
        return edge_score.view(batch_size, visible_entity_count, infrared_entity_count)

    @staticmethod
    def _sinkhorn(logits: torch.Tensor, iterations: int) -> torch.Tensor:
        log_assignment = logits
        for _ in range(iterations):
            log_assignment = log_assignment - torch.logsumexp(log_assignment, dim=-1, keepdim=True)
            log_assignment = log_assignment - torch.logsumexp(log_assignment, dim=-2, keepdim=True)
        return torch.exp(log_assignment)


class ReservedCrossModalEntityMatchingInterface(CrossModalEntityMatchingModule):
    pass
