from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_


@dataclass(frozen=True)
class EntityExtractionConfig:
    reduced_dim: int = 128
    peak_window: int = 5
    local_window: int = 5
    num_seeds: int = 8
    num_entities: int = 5
    propagation_steps: int = 3
    peak_temperature: float = 0.15
    local_sigma: float = 1.5
    mask_threshold: float = 0.5
    initial_radius: float = 1.5
    score_response_weight: float = 0.5
    score_membership_weight: float = 0.25
    score_affinity_weight: float = 0.25


class TargetGuidedEntityExtractor(nn.Module):
    def __init__(self, embed_dim: int, search_feat_size: Tuple[int, int], config: EntityExtractionConfig | None = None):
        super().__init__()
        self.config = config or EntityExtractionConfig()
        self.width, self.height = search_feat_size
        self.num_patches = self.width * self.height
        self.eps = 1e-6

        assert self.config.reduced_dim == 128, "The current implementation follows the requested C'=128 setup."
        assert self.config.peak_window == 5, "The current implementation follows the requested 5x5 peak neighborhood."
        assert self.config.local_window == 5, "The current implementation follows the requested 5x5 local graph."
        assert self.config.num_seeds == 8, "The current implementation follows the requested K=8 setup."
        assert self.config.num_entities == 5, "The current implementation follows the requested M=5 setup."

        reduced_dim = self.config.reduced_dim
        rel_dim = reduced_dim // 4
        edge_hidden_dim = max(reduced_dim, 96)

        self.search_norm = nn.LayerNorm(embed_dim)
        self.template_norm = nn.LayerNorm(embed_dim)
        self.dynamic_norm = nn.LayerNorm(embed_dim)

        self.search_proj = nn.Linear(embed_dim, reduced_dim)
        self.template_proj = nn.Linear(embed_dim, reduced_dim)
        self.dynamic_proj = nn.Linear(embed_dim, reduced_dim)

        self.response_gate = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, reduced_dim),
            nn.GELU(),
            nn.Linear(reduced_dim, 1),
        )

        self.radius_head = nn.Sequential(
            nn.Linear(reduced_dim + 1, reduced_dim // 2),
            nn.GELU(),
            nn.Linear(reduced_dim // 2, 1),
        )

        self.rel_embed = nn.Parameter(torch.zeros(self.config.local_window ** 2 - 1, rel_dim))

        edge_dim = reduced_dim * 4 + rel_dim + 8
        self.join_mlp = nn.Sequential(
            nn.Linear(edge_dim, edge_hidden_dim),
            nn.GELU(),
            nn.Linear(edge_hidden_dim, edge_hidden_dim // 2),
            nn.GELU(),
            nn.Linear(edge_hidden_dim // 2, 1),
        )

        keep_indices, offsets = self._build_neighbor_offsets(self.config.local_window)
        neighbor_index_map, neighbor_valid_map = self._build_neighbor_index_map(
            self.width,
            self.height,
            self.config.local_window,
        )
        coords = self._build_patch_coords(self.width, self.height)
        dist2 = (offsets.to(torch.float32) ** 2).sum(dim=-1)
        gaussian = torch.exp(-dist2 / (2 * (self.config.local_sigma ** 2)))

        self.register_buffer("neighbor_keep_indices", keep_indices, persistent=False)
        self.register_buffer("neighbor_index_map", neighbor_index_map, persistent=False)
        self.register_buffer("neighbor_valid_map", neighbor_valid_map, persistent=False)
        self.register_buffer("neighbor_offsets", offsets.to(torch.float32), persistent=False)
        self.register_buffer("neighbor_dist2", dist2, persistent=False)
        self.register_buffer("neighbor_gaussian_prior", gaussian, persistent=False)
        self.register_buffer("patch_coords", coords, persistent=False)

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

        trunc_normal_(self.rel_embed, std=.02)

        # Start from an unbiased static/dynamic template blend.
        nn.init.zeros_(self.response_gate[-1].weight)
        nn.init.constant_(self.response_gate[-1].bias, 0.)

        # Start from a stable, positive suppression radius around 1.5 patches.
        nn.init.zeros_(self.radius_head[-1].weight)
        nn.init.constant_(self.radius_head[-1].bias, self._inverse_softplus(self.config.initial_radius))

        # Start from conservative local connectivity to avoid early region flooding.
        nn.init.constant_(self.join_mlp[-1].bias, math.log(0.25 / 0.75))

    def forward(self, z_tokens: torch.Tensor, d_tokens: torch.Tensor, x_tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        batch_size, num_patches, embed_dim = x_tokens.shape
        assert num_patches == self.num_patches, f"Expected {self.num_patches} search patches, got {num_patches}."

        x_low = F.normalize(self.search_proj(self.search_norm(x_tokens)), dim=-1)
        z_low = F.normalize(self.template_proj(self.template_norm(z_tokens)), dim=-1)
        d_low = F.normalize(self.dynamic_proj(self.dynamic_norm(d_tokens)), dim=-1)

        response_z = torch.matmul(x_low, z_low.transpose(1, 2)).amax(dim=-1)
        response_d = torch.matmul(x_low, d_low.transpose(1, 2)).amax(dim=-1)
        response_gate = torch.sigmoid(self.response_gate(x_tokens)).squeeze(-1)
        raw_response = response_gate * response_z + (1. - response_gate) * response_d
        response_conf = raw_response.add(1.).mul(0.5).clamp_(0., 1.)
        response_map = response_conf.view(batch_size, self.height, self.width)

        peak_score_map = self._compute_peak_score_map(response_map)
        seed_score_map = peak_score_map * response_map
        radius_map = self._predict_radius(x_low, response_conf).view(batch_size, self.height, self.width)

        seed_indices, seed_scores, seed_radii, selected_seed_map = self._select_seeds(
            seed_score_map.view(batch_size, -1),
            radius_map.view(batch_size, -1),
        )

        local_graph_cache, join_prob, initial_affinity, candidate_masks, entity_stats = self._run_continuous_entity_propagation(
            x_low,
            x_tokens,
            response_conf,
            seed_score_map.view(batch_size, -1),
            seed_indices,
            seed_scores,
        )
        selected_entity_indices, selected_entity_scores = self._select_entities(entity_stats["entity_scores"], candidate_masks)

        selected_entity_masks = self._gather_from_entities(candidate_masks, selected_entity_indices)
        selected_entity_prototypes = self._gather_from_entities(entity_stats["entity_prototypes"], selected_entity_indices)
        selected_entity_centers = self._gather_from_entities(entity_stats["entity_centers"], selected_entity_indices)
        selected_entity_areas = self._gather_from_entities(entity_stats["entity_areas"], selected_entity_indices)
        selected_entity_internal_affinity = self._gather_from_entities(entity_stats["entity_internal_affinity"], selected_entity_indices)
        selected_entity_response = self._gather_from_entities(entity_stats["entity_response_mean"], selected_entity_indices)
        selected_entity_membership = self._gather_from_entities(entity_stats["entity_membership_mean"], selected_entity_indices)
        selected_seed_indices = self._gather_from_entities(seed_indices, selected_entity_indices)
        selected_seed_scores = self._gather_from_entities(seed_scores, selected_entity_indices)
        selected_seed_radii = self._gather_from_entities(seed_radii, selected_entity_indices)

        patch_coords = self.patch_coords.to(dtype=x_tokens.dtype, device=x_tokens.device).unsqueeze(0).expand(batch_size, -1, -1)
        entity_masks_hard = selected_entity_masks > self.config.mask_threshold
        matching_embeddings = F.normalize(selected_entity_prototypes, dim=-1)

        return {
            "response_map": response_map,
            "peak_score_map": peak_score_map,
            "seed_score_map": seed_score_map,
            "radius_map": radius_map,
            "selected_seed_map": selected_seed_map.view(batch_size, self.height, self.width),
            "seed_indices": seed_indices,
            "seed_scores": seed_scores,
            "seed_radii": seed_radii,
            "local_join_prob": join_prob,
            "local_initial_affinity": initial_affinity,
            "local_neighbor_valid": local_graph_cache["neighbor_valid"],
            "local_neighbor_offsets": self.neighbor_offsets.to(dtype=x_tokens.dtype, device=x_tokens.device),
            "patch_coords": patch_coords,
            "patch_features": x_tokens,
            "patch_features_reduced": x_low,
            "candidate_entity_masks": candidate_masks.view(batch_size, self.config.num_seeds, self.height, self.width),
            "candidate_entity_scores": entity_stats["entity_scores"],
            "entity_masks": selected_entity_masks.view(batch_size, self.config.num_entities, self.height, self.width),
            "entity_masks_flat": selected_entity_masks,
            "entity_masks_hard": entity_masks_hard.view(batch_size, self.config.num_entities, self.height, self.width),
            "entity_prototypes": selected_entity_prototypes,
            "entity_scores": selected_entity_scores,
            "entity_centers": selected_entity_centers,
            "entity_areas": selected_entity_areas,
            "entity_internal_affinity": selected_entity_internal_affinity,
            "entity_response_mean": selected_entity_response,
            "entity_membership_mean": selected_entity_membership,
            "entity_seed_indices": selected_seed_indices,
            "entity_seed_scores": selected_seed_scores,
            "entity_seed_radii": selected_seed_radii,
            "matching_embeddings": matching_embeddings,
            "entity_selection_indices": selected_entity_indices,
        }

    def _compute_peak_score_map(self, response_map: torch.Tensor) -> torch.Tensor:
        response_flat = response_map.view(response_map.shape[0], -1)
        neighborhoods = self._gather_local_neighbors(response_flat)
        neighbor_valid = self.neighbor_valid_map.to(device=response_map.device).unsqueeze(0)
        neighborhoods = neighborhoods.masked_fill(~neighbor_valid, -1e4)
        neighbor_max = neighborhoods.max(dim=-1).values.view_as(response_map)
        return torch.sigmoid((response_map - neighbor_max) / self.config.peak_temperature)

    def _predict_radius(self, x_low: torch.Tensor, response_conf: torch.Tensor) -> torch.Tensor:
        radius_input = torch.cat([x_low, response_conf.unsqueeze(-1)], dim=-1)
        return F.softplus(self.radius_head(radius_input)).squeeze(-1) + 1e-3

    def _select_seeds(self, seed_scores: torch.Tensor, radii: torch.Tensor):
        batch_size, num_patches = seed_scores.shape
        coords = self.patch_coords.to(dtype=seed_scores.dtype, device=seed_scores.device).unsqueeze(0).expand(batch_size, -1, -1)

        working_scores = seed_scores.clone()
        selected_indices = []
        selected_scores = []
        selected_radii = []
        selected_seed_map = torch.zeros_like(seed_scores)

        for _ in range(self.config.num_seeds):
            current_scores, current_indices = working_scores.max(dim=1)
            current_radii = torch.gather(radii, 1, current_indices.unsqueeze(1)).squeeze(1)

            selected_indices.append(current_indices)
            selected_scores.append(current_scores)
            selected_radii.append(current_radii)
            selected_seed_map.scatter_(
                1,
                current_indices.unsqueeze(1),
                current_scores.to(dtype=selected_seed_map.dtype).unsqueeze(1),
            )

            selected_coords = torch.gather(coords, 1, current_indices.view(batch_size, 1, 1).expand(-1, -1, 2)).squeeze(1)
            dist2 = ((coords - selected_coords.unsqueeze(1)) ** 2).sum(dim=-1)
            suppress = 1. - torch.exp(-dist2 / (2. * current_radii.unsqueeze(1).pow(2) + self.eps))
            working_scores = working_scores * suppress
            working_scores.scatter_(
                1,
                current_indices.unsqueeze(1),
                working_scores.new_full((batch_size, 1), -1.),
            )

        return (
            torch.stack(selected_indices, dim=1),
            torch.stack(selected_scores, dim=1),
            torch.stack(selected_radii, dim=1),
            selected_seed_map,
        )

    def _run_continuous_entity_propagation(
        self,
        x_low: torch.Tensor,
        x_tokens: torch.Tensor,
        response_conf: torch.Tensor,
        seed_scores_flat: torch.Tensor,
        seed_indices: torch.Tensor,
        seed_scores: torch.Tensor,
    ):
        local_graph_cache = self._build_local_graph_cache(x_low.shape[0], x_low.dtype, x_low.device)
        join_prob, initial_affinity = self._predict_join_probability(
            x_low,
            response_conf,
            seed_scores_flat,
            local_graph_cache,
        )
        candidate_masks = self._soft_region_growing(seed_indices, join_prob, local_graph_cache, response_conf)
        entity_stats = self._summarize_entities(
            candidate_masks,
            x_tokens,
            response_conf,
            join_prob,
            local_graph_cache,
            seed_scores,
        )
        return local_graph_cache, join_prob, initial_affinity, candidate_masks, entity_stats

    def _build_local_graph_cache(self, batch_size: int, dtype: torch.dtype, device: torch.device) -> Dict[str, torch.Tensor]:
        num_neighbors = self.neighbor_offsets.shape[0]
        return {
            "neighbor_valid": self.neighbor_valid_map.to(dtype=dtype, device=device).unsqueeze(0).expand(batch_size, -1, -1),
            "offset_features": self.neighbor_offsets.to(dtype=dtype, device=device).view(1, 1, num_neighbors, 2).expand(batch_size, self.num_patches, -1, -1),
            "dist_features": self.neighbor_dist2.to(dtype=dtype, device=device).view(1, 1, num_neighbors, 1).expand(batch_size, self.num_patches, -1, -1),
            "rel_embed": self.rel_embed.to(dtype=dtype, device=device).view(1, 1, num_neighbors, self.rel_embed.shape[-1]).expand(batch_size, self.num_patches, -1, -1),
        }

    def _predict_join_probability(
        self,
        x_low: torch.Tensor,
        response_conf: torch.Tensor,
        seed_scores: torch.Tensor,
        local_graph_cache: Dict[str, torch.Tensor],
    ):
        neighbor_feat = self._gather_local_neighbors(x_low)
        neighbor_response = self._gather_local_neighbors(response_conf)
        neighbor_seed = self._gather_local_neighbors(seed_scores)
        neighbor_valid = local_graph_cache["neighbor_valid"]

        center_feat = x_low.unsqueeze(2).expand(-1, -1, self.neighbor_offsets.shape[0], -1)
        center_response = response_conf.unsqueeze(-1).expand(-1, -1, self.neighbor_offsets.shape[0])
        center_seed = seed_scores.unsqueeze(-1).expand(-1, -1, self.neighbor_offsets.shape[0])

        abs_diff = (neighbor_feat - center_feat).abs()
        prod = neighbor_feat * center_feat

        initial_affinity = F.cosine_similarity(center_feat, neighbor_feat, dim=-1, eps=self.eps)
        initial_affinity = initial_affinity * self.neighbor_gaussian_prior.to(dtype=x_low.dtype, device=x_low.device).view(1, 1, -1)
        initial_affinity = initial_affinity * neighbor_valid

        edge_features = torch.cat(
            [
                center_feat,
                neighbor_feat,
                abs_diff,
                prod,
                local_graph_cache["offset_features"],
                local_graph_cache["dist_features"],
                local_graph_cache["rel_embed"],
                initial_affinity.unsqueeze(-1),
                center_response.unsqueeze(-1),
                neighbor_response.unsqueeze(-1),
                center_seed.unsqueeze(-1),
                neighbor_seed.unsqueeze(-1),
            ],
            dim=-1,
        )
        join_prob = torch.sigmoid(self.join_mlp(edge_features)).squeeze(-1) * neighbor_valid
        return join_prob, initial_affinity

    def _soft_region_growing(
        self,
        seed_indices: torch.Tensor,
        join_prob: torch.Tensor,
        local_graph_cache: Dict[str, torch.Tensor],
        response_conf: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = seed_indices.shape[0]
        num_seeds = seed_indices.shape[1]

        masks = torch.zeros(batch_size, num_seeds, self.num_patches, device=join_prob.device, dtype=join_prob.dtype)
        masks.scatter_(2, seed_indices.unsqueeze(-1), masks.new_ones((batch_size, num_seeds, 1)))

        neighbor_valid = local_graph_cache["neighbor_valid"]
        valid_denominator = neighbor_valid.unsqueeze(1).sum(dim=-1).clamp_min(1.)
        response_gate = response_conf.unsqueeze(1)

        for _ in range(self.config.propagation_steps):
            neighbor_mask = self._gather_local_neighbors(masks, patch_dim=2)

            propagated = neighbor_mask * join_prob.unsqueeze(1)
            propagated_max = propagated.amax(dim=-1)
            propagated_mean = propagated.sum(dim=-1) / valid_denominator
            grown = 0.5 * (propagated_max + propagated_mean) * response_gate
            masks = torch.maximum(masks, grown).clamp_(0., 1.)

        return masks

    def _summarize_entities(
        self,
        entity_masks: torch.Tensor,
        x_tokens: torch.Tensor,
        response_conf: torch.Tensor,
        join_prob: torch.Tensor,
        local_graph_cache: Dict[str, torch.Tensor],
        seed_scores: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        areas = entity_masks.sum(dim=-1).clamp_min(self.eps)
        prototypes = torch.matmul(entity_masks, x_tokens) / areas.unsqueeze(-1)

        response_mean = (entity_masks * response_conf.unsqueeze(1)).sum(dim=-1) / areas
        membership_mean = entity_masks.pow(2).sum(dim=-1) / areas

        coords = self.patch_coords.to(dtype=x_tokens.dtype, device=x_tokens.device).unsqueeze(0).expand(x_tokens.shape[0], -1, -1)
        centers = torch.matmul(entity_masks, coords) / areas.unsqueeze(-1)

        neighbor_mask = self._gather_local_neighbors(entity_masks, patch_dim=2)
        mask_center = entity_masks.unsqueeze(-1)
        neighbor_valid = local_graph_cache["neighbor_valid"]

        affinity_weight = mask_center * neighbor_mask * join_prob.unsqueeze(1)
        affinity_normalizer = (mask_center * neighbor_mask * neighbor_valid.unsqueeze(1)).sum(dim=(-1, -2)).clamp_min(self.eps)
        internal_affinity = affinity_weight.sum(dim=(-1, -2)) / affinity_normalizer

        entity_scores = (
            self.config.score_response_weight * response_mean
            + self.config.score_membership_weight * membership_mean
            + self.config.score_affinity_weight * internal_affinity
        )
        entity_scores = entity_scores * seed_scores.clamp_min(0.)

        return {
            "entity_areas": areas,
            "entity_prototypes": prototypes,
            "entity_centers": centers,
            "entity_response_mean": response_mean,
            "entity_membership_mean": membership_mean,
            "entity_internal_affinity": internal_affinity,
            "entity_scores": entity_scores,
        }

    def _select_entities(self, entity_scores: torch.Tensor, entity_masks: torch.Tensor):
        working_scores = entity_scores.clone()
        areas = entity_masks.sum(dim=-1).clamp_min(self.eps)
        selected_indices = []
        selected_scores = []

        for _ in range(self.config.num_entities):
            current_scores, current_indices = working_scores.max(dim=1)
            selected_indices.append(current_indices)
            selected_scores.append(current_scores)

            selected_masks = self._gather_from_entities(entity_masks, current_indices.unsqueeze(1)).squeeze(1)
            selected_areas = self._gather_from_entities(areas, current_indices.unsqueeze(1)).squeeze(1)

            overlap = torch.minimum(entity_masks, selected_masks.unsqueeze(1)).sum(dim=-1)
            overlap = overlap / torch.minimum(areas, selected_areas.unsqueeze(1)).clamp_min(self.eps)
            working_scores = working_scores * (1. - overlap)
            working_scores.scatter_(
                1,
                current_indices.unsqueeze(1),
                working_scores.new_full((working_scores.shape[0], 1), -1.),
            )

        return torch.stack(selected_indices, dim=1), torch.stack(selected_scores, dim=1)

    @staticmethod
    def _gather_from_entities(source: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        if source.dim() == 2:
            return torch.gather(source, 1, indices)

        expand_shape = list(indices.shape) + list(source.shape[2:])
        gather_index = indices
        for _ in range(source.dim() - 2):
            gather_index = gather_index.unsqueeze(-1)
        gather_index = gather_index.expand(*expand_shape)
        return torch.gather(source, 1, gather_index)

    @staticmethod
    def _build_patch_coords(width: int, height: int) -> torch.Tensor:
        grid_y, grid_x = torch.meshgrid(
            torch.arange(height, dtype=torch.float32),
            torch.arange(width, dtype=torch.float32),
            indexing='ij',
        )
        return torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)

    @staticmethod
    def _build_neighbor_offsets(window: int):
        radius = window // 2
        keep_indices = []
        offsets = []
        center = window ** 2 // 2
        index = 0
        for dv in range(-radius, radius + 1):
            for du in range(-radius, radius + 1):
                if index != center:
                    keep_indices.append(index)
                    offsets.append((du / max(radius, 1), dv / max(radius, 1)))
                index += 1
        return torch.tensor(keep_indices, dtype=torch.long), torch.tensor(offsets, dtype=torch.float32)

    @staticmethod
    def _build_neighbor_index_map(width: int, height: int, window: int):
        radius = window // 2
        neighbor_indices = []
        neighbor_valid = []

        for y in range(height):
            for x in range(width):
                center_index = y * width + x
                current_indices = []
                current_valid = []
                for dv in range(-radius, radius + 1):
                    for du in range(-radius, radius + 1):
                        if du == 0 and dv == 0:
                            continue
                        nx = x + du
                        ny = y + dv
                        valid = 0 <= nx < width and 0 <= ny < height
                        current_indices.append(ny * width + nx if valid else center_index)
                        current_valid.append(valid)
                neighbor_indices.append(current_indices)
                neighbor_valid.append(current_valid)

        return (
            torch.tensor(neighbor_indices, dtype=torch.long),
            torch.tensor(neighbor_valid, dtype=torch.bool),
        )

    def _gather_local_neighbors(self, source: torch.Tensor, patch_dim: int | None = None) -> torch.Tensor:
        original_dim = source.dim()
        if patch_dim is None:
            if original_dim == 2:
                patch_dim = 1
            elif source.shape[-2] == self.num_patches:
                patch_dim = original_dim - 2
            elif source.shape[-1] == self.num_patches:
                patch_dim = original_dim - 1
            else:
                raise ValueError(f"Unable to infer patch dimension for shape {tuple(source.shape)}.")

        squeeze_feature_dim = patch_dim == original_dim - 1
        if squeeze_feature_dim:
            source = source.unsqueeze(-1)

        source = source.movedim(patch_dim, -2).contiguous()
        source_flat = source.reshape(-1, self.num_patches, source.shape[-1])
        flat_source = source_flat.reshape(source_flat.shape[0] * self.num_patches, source_flat.shape[-1])

        neighbor_indices = self.neighbor_index_map.to(device=source.device)
        batch_offsets = torch.arange(source_flat.shape[0], device=source.device, dtype=neighbor_indices.dtype).view(-1, 1, 1) * self.num_patches
        flat_neighbor_indices = neighbor_indices.view(1, self.num_patches, -1) + batch_offsets
        gathered = flat_source[flat_neighbor_indices.reshape(-1)]
        gathered = gathered.view(source_flat.shape[0], self.num_patches, neighbor_indices.shape[1], source_flat.shape[-1])
        gathered = gathered.view(*source.shape[:-2], self.num_patches, neighbor_indices.shape[1], source.shape[-1])

        if squeeze_feature_dim:
            gathered = gathered.squeeze(-1)
        return gathered

    @staticmethod
    def _inverse_softplus(value: float) -> float:
        return math.log(math.expm1(value))
