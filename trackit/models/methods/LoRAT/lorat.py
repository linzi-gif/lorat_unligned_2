from typing import Tuple, Union, Iterable, Mapping, Optional, Any
import torch
import torch.nn as nn
from torch.nn.init import trunc_normal_
from trackit.models.backbone.dinov2 import DinoVisionTransformer, interpolate_pos_encoding
from .modules.patch_embed import PatchEmbedNoSizeCheck
from .modules.head.mlp import MlpAnchorFreeHead, Mlp
from .modules.entity_extractor import EntityExtractionConfig, TargetGuidedEntityExtractor
from .modules.entity_geometry_interface import EntityGeometryMiningConfig, EntityGeometryMiningModule
from .modules.cross_modal_entity_matching_interface import CrossModalEntityMatchingConfig, CrossModalEntityMatchingModule
from .modules.entity_structure_guided_refiner import EntityStructureGuidedFeatureRefiner, EntityStructureGuidedRefinerConfig
from .funcs.sample_data import generate_LoRAT_sample_data

class LoRAT_DINOv2(nn.Module):
    def __init__(self, vit: DinoVisionTransformer,
                 template_feat_size: Tuple[int, int],
                 search_region_feat_size: Tuple[int, int],
                 entity_extractor_cfg: Optional[Mapping[str, Any]] = None,
                 entity_geometry_cfg: Optional[Mapping[str, Any]] = None,
                 cross_modal_matching_cfg: Optional[Mapping[str, Any]] = None,
                 entity_refiner_cfg: Optional[Mapping[str, Any]] = None):
        super().__init__()
        assert template_feat_size[0] <= search_region_feat_size[0] and template_feat_size[1] <= search_region_feat_size[1]
        self.z_size = template_feat_size
        self.x_size = search_region_feat_size

        assert isinstance(vit, DinoVisionTransformer)
        self.patch_embed = PatchEmbedNoSizeCheck.build(vit.patch_embed)
        self.blocks = vit.blocks
        self.norm = vit.norm
        self.embed_dim = vit.embed_dim

        self.pos_embed = nn.Parameter(torch.empty(1, self.x_size[0] * self.x_size[1], self.embed_dim))
        self.pos_embed.data.copy_(interpolate_pos_encoding(vit.pos_embed.data[:, 1:, :],
                                                           self.x_size,
                                                           vit.patch_embed.patches_resolution,
                                                           num_prefix_tokens=0, interpolate_offset=0))
        self.token_type_embed = nn.Parameter(torch.empty(3, self.embed_dim))
        self.token_type_embed_new = nn.Parameter(torch.empty(5, self.embed_dim))
        trunc_normal_(self.token_type_embed_new, std=.02)
        self.fuse_search = Mlp(self.embed_dim * 2, out_features=self.embed_dim, num_layers=3)
        self.head = MlpAnchorFreeHead(self.embed_dim, self.x_size)

        entity_cfg_dict = dict(entity_extractor_cfg or {})
        entity_cfg_keys = EntityExtractionConfig.__dataclass_fields__.keys()
        entity_cfg = EntityExtractionConfig(**{k: v for k, v in entity_cfg_dict.items() if k in entity_cfg_keys})
        self.entity_extractor_v = TargetGuidedEntityExtractor(self.embed_dim, self.x_size, entity_cfg)
        self.entity_extractor_i = TargetGuidedEntityExtractor(self.embed_dim, self.x_size, entity_cfg)

        geometry_cfg_dict = dict(entity_geometry_cfg or {})
        geometry_cfg_keys = EntityGeometryMiningConfig.__dataclass_fields__.keys()
        geometry_cfg = EntityGeometryMiningConfig(**{k: v for k, v in geometry_cfg_dict.items() if k in geometry_cfg_keys})
        self.entity_geometry_interface = EntityGeometryMiningModule(self.embed_dim, geometry_cfg)

        matcher_cfg_dict = dict(cross_modal_matching_cfg or {})
        matcher_cfg_keys = CrossModalEntityMatchingConfig.__dataclass_fields__.keys()
        matcher_cfg = CrossModalEntityMatchingConfig(**{k: v for k, v in matcher_cfg_dict.items() if k in matcher_cfg_keys})
        self.cross_modal_entity_matching_interface = CrossModalEntityMatchingModule(geometry_cfg.graph_hidden_dim, matcher_cfg)

        refiner_cfg_dict = dict(entity_refiner_cfg or {})
        refiner_cfg_keys = EntityStructureGuidedRefinerConfig.__dataclass_fields__.keys()
        refiner_cfg = EntityStructureGuidedRefinerConfig(**{k: v for k, v in refiner_cfg_dict.items() if k in refiner_cfg_keys})
        self.entity_structure_guided_refiner = EntityStructureGuidedFeatureRefiner(
            self.embed_dim,
            geometry_cfg.graph_hidden_dim,
            refiner_cfg,
        )

    def forward(self, z: torch.Tensor, x: torch.Tensor, d: torch.Tensor,
                z_feat_mask: torch.Tensor, zi_feat_mask: torch.Tensor,
                  d_feat_mask: torch.Tensor, di_feat_mask: torch.Tensor):
        
        z_feat_v, z_feat_i = self._z_feat(z, z_feat_mask, zi_feat_mask)
        d_feat_v, d_feat_i = self._d_feat(d, d_feat_mask, di_feat_mask)
        x_feat_v, x_feat_i = self._x_feat(x)
        x_feat_v = self._fusion(z_feat_v, x_feat_v, d_feat_v)
        x_feat_i = self._fusion(z_feat_i, x_feat_i, d_feat_i)
        visible_entities = self.entity_extractor_v(z_feat_v, d_feat_v, x_feat_v)
        infrared_entities = self.entity_extractor_i(z_feat_i, d_feat_i, x_feat_i)
        visible_geometry = self.entity_geometry_interface(visible_entities)
        infrared_geometry = self.entity_geometry_interface(infrared_entities)
        cross_modal_matching = self.cross_modal_entity_matching_interface(visible_geometry, infrared_geometry)
        x_feat_v, x_feat_i, refinement_outputs = self.entity_structure_guided_refiner(
            x_feat_v,
            x_feat_i,
            visible_entities,
            infrared_entities,
            visible_geometry,
            infrared_geometry,
            cross_modal_matching,
        )
        x_feat = self._fuse_search(x_feat_v, x_feat_i)
        outputs = self.head(x_feat)
        outputs['entity_outputs'] = self._pack_entity_outputs_for_criterion(
            visible_entities,
            infrared_entities,
            cross_modal_matching,
            refinement_outputs,
        )
        return outputs

    def _z_feat(self, z: torch.Tensor, z_feat_mask: torch.Tensor, zi_feat_mask: torch.Tensor):
        z_v = self.patch_embed(z[:, :3])
        z_i = self.patch_embed(z[:, 3:])

        z_W, z_H = self.z_size
        z_v = z_v + self.pos_embed.view(1, self.x_size[1], self.x_size[0], self.embed_dim)[:, : z_H, : z_W, :].reshape(
            1, z_H * z_W, self.embed_dim)
        z_v = z_v + self.token_type_embed_new[:2][z_feat_mask.flatten(1)]

        z_i = z_i + self.pos_embed.view(1, self.x_size[1], self.x_size[0], self.embed_dim)[:, : z_H, : z_W, :].reshape(
            1, z_H * z_W, self.embed_dim)
        z_i = z_i + self.token_type_embed_new[:2][zi_feat_mask.flatten(1)]

        return z_v, z_i

    def _d_feat(self, d: torch.Tensor, d_feat_mask: torch.Tensor, di_feat_mask: torch.Tensor):
        d_v = self.patch_embed(d[:, :3])
        d_i = self.patch_embed(d[:, 3:])

        d_W, d_H = self.z_size
        d_v = d_v + self.pos_embed.view(1, self.x_size[1], self.x_size[0], self.embed_dim)[:, : d_H, : d_W, :].reshape(
            1, d_H * d_W, self.embed_dim)
        d_v = d_v + self.token_type_embed_new[2:4][d_feat_mask.flatten(1)]

        d_i = d_i + self.pos_embed.view(1, self.x_size[1], self.x_size[0], self.embed_dim)[:, : d_H, : d_W, :].reshape(
            1, d_H * d_W, self.embed_dim)
        d_i = d_i + self.token_type_embed_new[2:4][di_feat_mask.flatten(1)]

        return d_v, d_i

    def _x_feat(self, x: torch.Tensor):
        x_v = self.patch_embed(x[:, :3])
        x_i = self.patch_embed(x[:, 3:])

        x_v = x_v + self.pos_embed
        x_v = x_v + self.token_type_embed_new[4].view(1, 1, self.embed_dim)
        x_i = x_i + self.pos_embed
        x_i = x_i + self.token_type_embed_new[4].view(1, 1, self.embed_dim)
        return x_v, x_i

    def _fusion(self, z_feat: torch.Tensor, x_feat: torch.Tensor, d_feat: torch.Tensor):
        fusion_feat = torch.cat((z_feat, x_feat, d_feat), dim=1)
        for i in range(len(self.blocks)):
            fusion_feat = self.blocks[i](fusion_feat)
        fusion_feat = self.norm(fusion_feat)
        return self._split_search(fusion_feat, z_feat.shape[1], x_feat.shape[1])
    
    def _split_search(self, feat,  z_len, x_len):
        search = feat[:, z_len:z_len + x_len, :]
        return search
    
    def _fuse_search(self, search_v, search_i):
        search = torch.cat([search_v, search_i], dim=2)
        return self.fuse_search(search)
        # return search_v

    @staticmethod
    def _pack_entity_outputs_for_criterion(
        visible_entities: Mapping[str, torch.Tensor],
        infrared_entities: Mapping[str, torch.Tensor],
        cross_modal_matching: Mapping[str, torch.Tensor],
        refinement_outputs: Mapping[str, torch.Tensor],
    ) -> Mapping[str, Mapping[str, torch.Tensor]]:
        # Keep only the tensors that the training criterion really consumes so
        # large research/debug intermediates can be released after forward.
        return {
            'visible': {
                'response_map': visible_entities['response_map'],
                'entity_masks_flat': visible_entities['entity_masks_flat'],
                'entity_scores': visible_entities['entity_scores'],
            },
            'infrared': {
                'response_map': infrared_entities['response_map'],
                'entity_masks_flat': infrared_entities['entity_masks_flat'],
                'entity_scores': infrared_entities['entity_scores'],
            },
            'cross_modal_matching': {
                'entity_match_scores': cross_modal_matching['entity_match_scores'],
            },
            'refinement': dict(refinement_outputs),
        }
    
    def get_sample_data(self, batch_size: int,
                        device: torch.device,
                        dtype: torch.dtype, _) -> Union[torch.Tensor, Iterable, Mapping]:
        return generate_LoRAT_sample_data(self.z_size, self.x_size, self.patch_embed.patch_size,
                                          batch_size, device, dtype)
