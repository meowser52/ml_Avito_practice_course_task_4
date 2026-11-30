"""Joint image/mask transforms (torchvision.transforms.v2).

Geometric ops are applied to both the image and the mask (nearest interpolation for the
mask); photometric ops touch the image only. Evaluation uses a plain resize to a square.
"""

import logging
from typing import List

import torch
from omegaconf import DictConfig
from torchvision import tv_tensors
from torchvision.transforms import v2

logger = logging.getLogger(__name__)


def _to_float_and_normalize(cfg: DictConfig) -> List[v2.Transform]:
    return [
        v2.ToDtype(dtype={tv_tensors.Image: torch.float32, "others": None}, scale=True),
        v2.Normalize(mean=list(cfg.data.mean), std=list(cfg.data.std)),
    ]


def build_train_transform(cfg: DictConfig) -> v2.Compose:
    aug = cfg.aug
    size = (int(cfg.data.image_size), int(cfg.data.image_size))
    ops: List[v2.Transform] = []
    if aug.random_resized_crop:
        ops.append(
            v2.RandomResizedCrop(
                size=size, scale=tuple(aug.rrc_scale), ratio=tuple(aug.rrc_ratio), antialias=True
            )
        )
    else:
        ops.append(v2.Resize(size=size, antialias=True))
    if aug.hflip_p > 0:
        ops.append(v2.RandomHorizontalFlip(p=aug.hflip_p))
    if aug.affine_p > 0:
        affine = v2.RandomAffine(
            degrees=aug.degrees, translate=(aug.translate, aug.translate), scale=tuple(aug.scale)
        )
        ops.append(v2.RandomApply([affine], p=aug.affine_p))
    if aug.color_jitter_p > 0:
        jitter = v2.ColorJitter(
            brightness=aug.brightness, contrast=aug.contrast, saturation=aug.saturation, hue=aug.hue
        )
        ops.append(v2.RandomApply([jitter], p=aug.color_jitter_p))
    if aug.grayscale_p > 0:
        ops.append(v2.RandomGrayscale(p=aug.grayscale_p))
    if aug.blur_p > 0:
        blur = v2.GaussianBlur(kernel_size=int(aug.blur_kernel), sigma=tuple(aug.blur_sigma))
        ops.append(v2.RandomApply([blur], p=aug.blur_p))
    transform = v2.Compose(ops + _to_float_and_normalize(cfg))
    logger.debug("Train transform: %s", transform)
    return transform


def build_eval_transform(cfg: DictConfig) -> v2.Compose:
    """Squash-resize to SxS (the network input); the mask, if given, is resized with nearest."""
    size = (int(cfg.data.image_size), int(cfg.data.image_size))
    return v2.Compose([v2.Resize(size=size, antialias=True)] + _to_float_and_normalize(cfg))


__all__ = ["build_train_transform", "build_eval_transform"]
