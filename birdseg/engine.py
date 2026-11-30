"""One training epoch and one validation pass (IoU at the original resolution)."""

import logging
from dataclasses import dataclass
from typing import Dict, Optional

import torch
from omegaconf import DictConfig
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from .config import target_min_values
from .data import sizes_of
from .metrics import IoUMeter, iou_score
from .postprocess import flip_tta, prob_to_logit, upsample_logits
from .utils import ModelEma

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StepContext:
    device: torch.device
    amp_dtype: Optional[torch.dtype]
    channels_last: bool


def _to_input(images: torch.Tensor, ctx: StepContext) -> torch.Tensor:
    images = images.to(ctx.device, non_blocking=True)
    if ctx.channels_last:
        images = images.contiguous(memory_format=torch.channels_last)
    return images


def autocast_context(ctx: StepContext) -> torch.autocast:
    return torch.autocast(
        device_type=ctx.device.type,
        dtype=ctx.amp_dtype or torch.float32,
        enabled=ctx.amp_dtype is not None,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    ctx: StepContext,
    cfg: DictConfig,
    writer: Optional[SummaryWriter],
    global_step: int,
    ema: Optional[ModelEma] = None,
) -> Dict[str, float]:
    model.train()
    totals: Dict[str, float] = {}
    seen = 0
    for batch in loader:
        images = _to_input(batch["image"], ctx)
        targets = batch["target"].to(ctx.device, non_blocking=True)
        with autocast_context(ctx):
            logits = model(images)
        loss, parts = criterion(logits, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {global_step}: {parts}")
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if cfg.train.grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        if ema is not None:
            ema.update(model)
        batch_size = images.shape[0]
        seen += batch_size
        for name, value in {"loss": float(loss.detach()), **parts}.items():
            totals[name] = totals.get(name, 0.0) + value * batch_size
        global_step += 1
        if writer is not None and global_step % cfg.train.log_every == 0:
            writer.add_scalar("train_step/loss", float(loss.detach()), global_step)
            writer.add_scalar("train_step/lr_decoder", optimizer.param_groups[-1]["lr"], global_step)
    stats = {name: value / max(seen, 1) for name, value in totals.items()}
    stats["global_step"] = float(global_step)
    return stats


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    ctx: StepContext,
    cfg: DictConfig,
    tta: bool = False,
) -> Dict[str, float]:
    """Loss at network resolution + IoU of every output channel against every GT rule.

    `iou/<t>` is channel t vs GT rule t (what that channel is trained for);
    `cross/<p>_vs_<g>` is channel p vs GT rule g.
    """
    model.eval()
    rules = target_min_values(cfg)
    names, min_values = list(rules), list(rules.values())
    logit_threshold = prob_to_logit(float(cfg.infer.threshold))
    meter = IoUMeter()
    loss_sums: Dict[str, float] = {}
    seen = 0
    for batch in loader:
        images = _to_input(batch["image"], ctx)
        targets = batch["target"].to(ctx.device, non_blocking=True)
        with autocast_context(ctx):
            logits = flip_tta(model, images) if tta else model(images)
        loss, parts = criterion(logits, targets)
        for name, value in {"loss": float(loss), **parts}.items():
            loss_sums[name] = loss_sums.get(name, 0.0) + value * images.shape[0]
        seen += images.shape[0]
        logits = logits.float()
        for i, (full_mask, size) in enumerate(zip(batch["full_mask"], sizes_of(batch), strict=True)):
            preds = upsample_logits(logits[i], size) > logit_threshold
            full_mask = full_mask.to(ctx.device, non_blocking=True)
            gts = [full_mask >= v for v in min_values]
            for p, p_name in enumerate(names):
                for g, g_name in enumerate(names):
                    key = f"iou/{p_name}" if p == g else f"cross/{p_name}_vs_{g_name}"
                    meter.update(key, iou_score(preds[p], gts[g]))
    return {**{name: value / max(seen, 1) for name, value in loss_sums.items()}, **meter.summary()}


__all__ = ["StepContext", "autocast_context", "train_one_epoch", "validate"]
