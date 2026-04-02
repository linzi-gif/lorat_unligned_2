import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from trackit.criteria import CriterionOutput
from trackit.criteria.modules.iou_loss import bbox_overlaps
from trackit.miscellanies.torch.distributed.reduce_mean import reduce_mean_


@dataclass(frozen=True)
class AuxiliaryLossConfig:
    response_weight: float = 0.12
    entity_weight: float = 0.06
    match_weight: float = 0.08
    warmup_start_ratio: float = 0.10
    warmup_end_ratio: float = 0.30
    loss_cap_ratio: float = 0.30
    entity_rank_margin: float = 0.10
    match_temperature: float = 0.30


class SimpleCriteria(nn.Module):
    def __init__(self, cls_loss: nn.Module, bbox_reg_loss: nn.Module,
                 iou_aware_classification_score: bool,
                 cls_loss_weight: float, bbox_reg_loss_weight: float,
                 cls_loss_display_name: str, bbox_reg_loss_display_name: str,
                 auxiliary_loss_config: AuxiliaryLossConfig | None = None,
                 num_total_iterations: int = 0):
        super().__init__()
        self.cls_loss = cls_loss
        self.bbox_reg_loss = bbox_reg_loss
        self.iou_aware_classification_score = iou_aware_classification_score
        self.cls_loss_weight = cls_loss_weight
        self.bbox_reg_loss_weight = bbox_reg_loss_weight
        self.cls_loss_display_name = cls_loss_display_name
        self.bbox_reg_loss_display_name = bbox_reg_loss_display_name
        self._across_all_nodes_normalization = True
        self.auxiliary_loss_config = auxiliary_loss_config or AuxiliaryLossConfig()
        self.num_total_iterations = max(int(num_total_iterations), 0)
        self.eps = 1e-6
        self.register_buffer('_train_iteration', torch.zeros((), dtype=torch.long), persistent=False)

    def forward(self, outputs: dict, targets: dict):
        num_positive_samples = targets['num_positive_samples']
        assert isinstance(num_positive_samples, torch.Tensor)

        reduce_mean_(num_positive_samples)  # caution: inplace update
        num_positive_samples.clamp_(min=1.)

        predicted_score_map = outputs['score_map'].to(torch.float)
        predicted_bboxes = outputs['boxes'].to(torch.float)
        groundtruth_bboxes = targets['boxes']

        N, H, W = predicted_score_map.shape

        # shape: (num_positive_samples, )
        positive_sample_batch_dim_index = targets['positive_sample_batch_dim_indices']
        # shape: (num_positive_samples, )
        positive_sample_feature_map_dim_index = targets['positive_sample_map_dim_indices']

        has_positive_samples = positive_sample_batch_dim_index is not None

        if has_positive_samples:
            predicted_bboxes = predicted_bboxes.view(N, H * W, 4)
            predicted_bboxes = predicted_bboxes[positive_sample_batch_dim_index, positive_sample_feature_map_dim_index]
            groundtruth_bboxes = groundtruth_bboxes[positive_sample_batch_dim_index]

        with torch.no_grad():
            groundtruth_response_map = torch.zeros((N, H * W),  dtype=torch.float32, device=predicted_score_map.device)
            if self.iou_aware_classification_score:
                groundtruth_response_map.index_put_(
                    (positive_sample_batch_dim_index, positive_sample_feature_map_dim_index),
                    bbox_overlaps(groundtruth_bboxes, predicted_bboxes, is_aligned=True))
            else:
                groundtruth_response_map[positive_sample_batch_dim_index, positive_sample_feature_map_dim_index] = 1.

        cls_loss = self.cls_loss(predicted_score_map.view(N, -1), groundtruth_response_map).sum() / num_positive_samples

        if has_positive_samples:
            reg_loss = self.bbox_reg_loss(predicted_bboxes, groundtruth_bboxes).sum() / num_positive_samples
        else:
            reg_loss = predicted_bboxes.mean() * 0

        if self.cls_loss_weight != 1.:
            cls_loss = cls_loss * self.cls_loss_weight
        if self.bbox_reg_loss_weight != 1.:
            reg_loss = reg_loss * self.bbox_reg_loss_weight

        main_loss = cls_loss + reg_loss
        response_target_map = groundtruth_response_map.view(N, H, W)

        aux_response_loss = main_loss.new_zeros(())
        aux_entity_loss = main_loss.new_zeros(())
        aux_match_loss = main_loss.new_zeros(())
        warmup_factor = self._compute_auxiliary_warmup_factor()
        aux_debug_metrics = {}

        if 'entity_outputs' in outputs and warmup_factor > 0.:
            aux_response_raw, aux_entity_raw, aux_match_raw, aux_debug_metrics = self._compute_auxiliary_losses(
                outputs['entity_outputs'],
                response_target_map,
            )
            aux_response_loss = self._apply_auxiliary_weight(
                aux_response_raw,
                self.auxiliary_loss_config.response_weight * warmup_factor,
                main_loss,
            )
            aux_entity_loss = self._apply_auxiliary_weight(
                aux_entity_raw,
                self.auxiliary_loss_config.entity_weight * warmup_factor,
                main_loss,
            )
            aux_match_loss = self._apply_auxiliary_weight(
                aux_match_raw,
                self.auxiliary_loss_config.match_weight * warmup_factor,
                main_loss,
            )

        total_loss = main_loss + aux_response_loss + aux_entity_loss + aux_match_loss

        cls_loss_cpu = cls_loss.detach().cpu().item()
        reg_loss_cpu = reg_loss.detach().cpu().item()
        aux_response_cpu = aux_response_loss.detach().cpu().item()
        aux_entity_cpu = aux_entity_loss.detach().cpu().item()
        aux_match_cpu = aux_match_loss.detach().cpu().item()

        metrics = {
            f'Loss/{self.cls_loss_display_name}': cls_loss_cpu,
            f'Loss/{self.bbox_reg_loss_display_name}': reg_loss_cpu,
            'Loss/aux_response': aux_response_cpu,
            'Loss/aux_entity': aux_entity_cpu,
            'Loss/aux_match': aux_match_cpu,
            'Loss/aux_total': aux_response_cpu + aux_entity_cpu + aux_match_cpu,
        }
        extra_metrics = {
            f'Loss/{self.cls_loss_display_name}_unscale': cls_loss_cpu / self.cls_loss_weight,
            f'Loss/{self.bbox_reg_loss_display_name}_unscale': reg_loss_cpu / self.bbox_reg_loss_weight,
            'Debug/Aux/warmup_factor': warmup_factor,
        }
        extra_metrics.update(aux_debug_metrics)

        if self.training:
            self._train_iteration.add_(1)

        return CriterionOutput(total_loss, metrics, extra_metrics)

    def _compute_auxiliary_warmup_factor(self) -> float:
        if self.num_total_iterations <= 0:
            return 1.0

        start_iteration = int(self.num_total_iterations * self.auxiliary_loss_config.warmup_start_ratio)
        end_iteration = int(self.num_total_iterations * self.auxiliary_loss_config.warmup_end_ratio)
        current_iteration = int(self._train_iteration.item())

        if end_iteration <= start_iteration:
            return 1.0 if current_iteration >= start_iteration else 0.0
        if current_iteration <= start_iteration:
            return 0.0
        if current_iteration >= end_iteration:
            return 1.0
        return float(current_iteration - start_iteration) / float(end_iteration - start_iteration)

    def _apply_auxiliary_weight(self, aux_loss: torch.Tensor, weight: float, main_loss: torch.Tensor) -> torch.Tensor:
        if weight <= 0.:
            return aux_loss * 0.

        scaled_loss = aux_loss * weight
        if self.auxiliary_loss_config.loss_cap_ratio > 0.:
            loss_budget = main_loss.detach() * self.auxiliary_loss_config.loss_cap_ratio
            scale = torch.clamp(loss_budget / scaled_loss.detach().clamp_min(self.eps), max=1.0)
            scaled_loss = scaled_loss * scale
        return scaled_loss

    def _compute_auxiliary_losses(self, entity_outputs: dict, response_target_map: torch.Tensor):
        visible_outputs = entity_outputs['visible']
        infrared_outputs = entity_outputs['infrared']
        matching_outputs = entity_outputs['cross_modal_matching']
        refinement_outputs = entity_outputs.get('refinement', {})

        response_target_map = response_target_map.to(dtype=torch.float32)

        visible_response = visible_outputs['response_map'].to(torch.float)
        infrared_response = infrared_outputs['response_map'].to(torch.float)
        response_loss = 0.5 * (
            self._binary_mask_loss(visible_response, response_target_map)
            + self._binary_mask_loss(infrared_response, response_target_map)
        )

        positive_mask = response_target_map.flatten(1).sum(dim=-1) > 0
        entity_loss = visible_response.mean() * 0.
        match_loss = visible_response.mean() * 0.

        visible_best_iou = visible_response.mean() * 0.
        infrared_best_iou = visible_response.mean() * 0.
        positive_match_score = visible_response.mean() * 0.

        if positive_mask.any():
            gt_mask_flat = response_target_map[positive_mask].flatten(1)

            visible_masks = visible_outputs['entity_masks_flat'][positive_mask].to(torch.float)
            infrared_masks = infrared_outputs['entity_masks_flat'][positive_mask].to(torch.float)
            visible_entity_scores = visible_outputs['entity_scores'][positive_mask].to(torch.float)
            infrared_entity_scores = infrared_outputs['entity_scores'][positive_mask].to(torch.float)
            entity_match_scores = matching_outputs['entity_match_scores'][positive_mask].to(torch.float)

            visible_iou = self._soft_iou_per_entity(visible_masks, gt_mask_flat)
            infrared_iou = self._soft_iou_per_entity(infrared_masks, gt_mask_flat)

            visible_best_iou, visible_best_index = visible_iou.max(dim=1)
            infrared_best_iou, infrared_best_index = infrared_iou.max(dim=1)

            entity_mask_loss = 1. - 0.5 * (visible_best_iou.mean() + infrared_best_iou.mean())
            entity_rank_loss = 0.5 * (
                self._entity_rank_loss(visible_entity_scores, visible_best_index)
                + self._entity_rank_loss(infrared_entity_scores, infrared_best_index)
            )
            entity_loss = entity_mask_loss + 0.5 * entity_rank_loss

            batch_indices = torch.arange(entity_match_scores.shape[0], device=entity_match_scores.device)
            row_logits = entity_match_scores[batch_indices, visible_best_index] / self.auxiliary_loss_config.match_temperature
            col_logits = entity_match_scores.permute(0, 2, 1)[batch_indices, infrared_best_index] / self.auxiliary_loss_config.match_temperature
            match_loss = F.cross_entropy(row_logits, infrared_best_index) + F.cross_entropy(col_logits, visible_best_index)
            positive_match_score = entity_match_scores[batch_indices, visible_best_index, infrared_best_index].mean()

        debug_metrics = {
            'Debug/Aux/visible_response_mean': visible_response.mean().detach().cpu().item(),
            'Debug/Aux/infrared_response_mean': infrared_response.mean().detach().cpu().item(),
            'Debug/Aux/visible_best_entity_iou': visible_best_iou.mean().detach().cpu().item(),
            'Debug/Aux/infrared_best_entity_iou': infrared_best_iou.mean().detach().cpu().item(),
            'Debug/Aux/positive_entity_match_score': positive_match_score.detach().cpu().item(),
            'Debug/Aux/visible_entity_score_max': visible_outputs['entity_scores'].max(dim=1).values.mean().detach().cpu().item(),
            'Debug/Aux/infrared_entity_score_max': infrared_outputs['entity_scores'].max(dim=1).values.mean().detach().cpu().item(),
        }

        if 'visible_refine_gate' in refinement_outputs:
            debug_metrics['Debug/Aux/visible_refine_gate_mean'] = refinement_outputs['visible_refine_gate'].to(torch.float).mean().detach().cpu().item()
        if 'infrared_refine_gate' in refinement_outputs:
            debug_metrics['Debug/Aux/infrared_refine_gate_mean'] = refinement_outputs['infrared_refine_gate'].to(torch.float).mean().detach().cpu().item()
        if 'pair_weights' in refinement_outputs:
            debug_metrics['Debug/Aux/pair_weight_max'] = refinement_outputs['pair_weights'].to(torch.float).amax(dim=(-1, -2)).mean().detach().cpu().item()

        return response_loss, entity_loss, match_loss, debug_metrics

    def _binary_mask_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prediction = prediction.clamp(min=self.eps, max=1. - self.eps)
        prediction_logits = torch.logit(prediction)
        bce = F.binary_cross_entropy_with_logits(prediction_logits, target, reduction='none').mean(dim=(1, 2))

        prediction_flat = prediction.flatten(1)
        target_flat = target.flatten(1)
        numerator = 2. * (prediction_flat * target_flat).sum(dim=-1)
        denominator = prediction_flat.sum(dim=-1) + target_flat.sum(dim=-1)
        dice = 1. - (numerator + 1.) / (denominator + 1.)
        return 0.5 * (bce + dice).mean()

    def _soft_iou_per_entity(self, entity_masks: torch.Tensor, gt_mask_flat: torch.Tensor) -> torch.Tensor:
        gt_mask_flat = gt_mask_flat.unsqueeze(1)
        intersection = (entity_masks * gt_mask_flat).sum(dim=-1)
        union = entity_masks.sum(dim=-1) + gt_mask_flat.sum(dim=-1) - intersection
        return (intersection + self.eps) / (union + self.eps)

    def _entity_rank_loss(self, entity_scores: torch.Tensor, positive_index: torch.Tensor) -> torch.Tensor:
        positive_score = torch.gather(entity_scores, 1, positive_index.unsqueeze(1)).squeeze(1)
        negative_scores = entity_scores.masked_fill(
            F.one_hot(positive_index, num_classes=entity_scores.shape[1]).bool(),
            -1e4,
        )
        hardest_negative = negative_scores.max(dim=1).values
        return F.relu(self.auxiliary_loss_config.entity_rank_margin - positive_score + hardest_negative).mean()
