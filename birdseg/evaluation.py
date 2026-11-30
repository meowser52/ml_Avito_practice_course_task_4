"""Validation metric for a checkpoint, and IoU between a folder of predictions and a folder of GT.

Metric names say which output channel is scored against which GT rule:
`iou/<channel>_vs_gt_<rule>`, e.g. `iou/majority_vs_gt_majority` is the main metric.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from .config import target_min_values, target_names
from .data import build_dataset, find_pairs, list_files, read_binary_mask, read_mask, sizes_of
from .inference import Predictor, make_loader
from .metrics import IoUMeter, iou_score
from .postprocess import save_mask_png
from .transforms import build_eval_transform

logger = logging.getLogger(__name__)


def metric_key(channel: str, rule: str) -> str:
    return f"iou/{channel}_vs_gt_{rule}"


@torch.no_grad()
def evaluate_split(predictor: Predictor, split_dir: Path, batch_size: int = 16, num_workers: int = 4,
                   save_dir: Optional[Path] = None) -> Dict[str, object]:
    """Predict every image of `split_dir/images` and score it against `split_dir/gt` (original size).

    The predicted channel (`predictor.channel`) is scored against every GT rule of the config.
    """
    cfg = predictor.cfg
    rules = target_min_values(cfg)
    channel = target_names(cfg)[predictor.channel]
    dataset = build_dataset(cfg.data.dataset, samples=find_pairs(split_dir), transform=build_eval_transform(cfg),
                            min_values=[], keep_full_mask=True)
    meter = IoUMeter()
    per_image: List[Dict[str, object]] = []
    for batch in make_loader(dataset, batch_size, num_workers):
        masks = predictor(batch["image"], sizes_of(batch))
        for key, mask, full_mask in zip(batch["key"], masks, batch["full_mask"], strict=True):
            full_mask = full_mask.to(mask.device)
            row: Dict[str, object] = {"key": key}
            for rule, min_value in rules.items():
                value = iou_score(mask, full_mask >= min_value)
                meter.update(metric_key(channel, rule), value)
                row[rule] = value
            per_image.append(row)
            if save_dir is not None:
                save_mask_png(mask, save_dir, key)
    summary = meter.summary()
    logger.info("Channel %r on %d images: %s", channel, len(per_image), {k: round(v, 4) for k, v in summary.items()})
    return {"n_images": len(per_image), "channel": channel, "gt_rules": rules, "metrics": summary,
            "per_image": per_image}


def evaluate_folders(pred_dir: Path, gt_dir: Path, min_values: Sequence[int] = (128,)) -> Dict[str, object]:
    """IoU of saved predictions vs GT masks, paired by relative path without extension.

    A missing prediction counts as an empty mask (IoU 0 unless the GT is empty too).
    """
    gt_dir = Path(gt_dir)
    if (gt_dir / "gt").is_dir():  # a split folder was given
        gt_dir = gt_dir / "gt"
    preds = list_files(Path(pred_dir), (".png",))
    gts = list_files(gt_dir, (".png",))
    if not gts:
        raise RuntimeError(f"No GT masks in {gt_dir}")
    missing = sorted(gts.keys() - preds.keys())
    extra = sorted(preds.keys() - gts.keys())
    if len(missing) == len(gts):
        raise RuntimeError(f"No prediction in {pred_dir} matches a GT mask in {gt_dir} (relative paths differ?)")
    if missing:
        logger.warning("%d GT masks have no prediction (scored as empty), e.g. %s", len(missing), missing[:3])
    if extra:
        logger.warning("%d predictions have no GT and are ignored, e.g. %s", len(extra), extra[:3])
    meter = IoUMeter()
    for key in sorted(gts):
        gt = read_mask(gts[key])
        pred = read_binary_mask(preds[key]) if key in preds else np.zeros(gt.shape, dtype=bool)
        if pred.shape != gt.shape:
            raise ValueError(f"{key}: prediction {pred.shape} vs GT {gt.shape}")
        for min_value in min_values:
            meter.update(f"iou/pred_vs_gt>={min_value}", iou_score(pred, gt >= min_value))
    return {"n_images": len(gts), "n_missing": len(missing), "n_extra": len(extra), "metrics": meter.summary()}


__all__ = ["evaluate_split", "evaluate_folders", "metric_key"]
