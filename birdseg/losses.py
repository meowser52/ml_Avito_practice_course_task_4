"""BCE + soft Dice (+ optional Lovasz hinge), computed per output channel (target)."""

import logging
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import nn

logger = logging.getLogger(__name__)


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Per-image soft Dice, averaged over the batch -> one value per channel, shape (C,)."""
    probs = torch.sigmoid(logits)
    intersection = (probs * targets).sum(dim=(2, 3))
    denominator = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
    dice = (2.0 * intersection + smooth) / (denominator + smooth)
    return (1.0 - dice).mean(dim=0)


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1.0 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union
    jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def lovasz_hinge_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Lovasz hinge (Berman et al., 2018), per image, averaged over the batch -> (C,)."""
    batch, channels = logits.shape[:2]
    losses = torch.zeros(channels, device=logits.device, dtype=torch.float32)
    for c in range(channels):
        for b in range(batch):
            logit = logits[b, c].reshape(-1)
            label = targets[b, c].reshape(-1)
            signs = 2.0 * label - 1.0
            errors = 1.0 - logit * signs
            errors_sorted, perm = torch.sort(errors, descending=True)
            grad = _lovasz_grad(label[perm])
            losses[c] += torch.dot(F.relu(errors_sorted), grad)
    return losses / batch


class SegmentationLoss(nn.Module):
    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        n_targets = len(cfg.data.targets)
        weights = cfg.loss.target_weights
        weights_list: List[float] = [1.0] * n_targets if weights is None else [float(w) for w in weights]
        if len(weights_list) != n_targets:
            raise ValueError(f"loss.target_weights needs {n_targets} values, got {weights_list}")
        self.register_buffer("target_weights", torch.tensor(weights_list) / sum(weights_list))
        self.bce_weight = float(cfg.loss.bce_weight)
        self.dice_weight = float(cfg.loss.dice_weight)
        self.lovasz_weight = float(cfg.loss.lovasz_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        logits = logits.float()
        per_channel = torch.zeros(logits.shape[1], device=logits.device)
        parts: Dict[str, float] = {}
        if self.bce_weight > 0:
            bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none").mean(dim=(0, 2, 3))
            per_channel = per_channel + self.bce_weight * bce
            parts["bce"] = float((bce * self.target_weights).sum().detach())
        if self.dice_weight > 0:
            dice = soft_dice_loss(logits, targets)
            per_channel = per_channel + self.dice_weight * dice
            parts["dice"] = float((dice * self.target_weights).sum().detach())
        if self.lovasz_weight > 0:
            lovasz = lovasz_hinge_loss(logits, targets)
            per_channel = per_channel + self.lovasz_weight * lovasz
            parts["lovasz"] = float((lovasz * self.target_weights).sum().detach())
        loss = (per_channel * self.target_weights).sum()
        return loss, parts


__all__ = ["SegmentationLoss", "soft_dice_loss", "lovasz_hinge_loss"]
