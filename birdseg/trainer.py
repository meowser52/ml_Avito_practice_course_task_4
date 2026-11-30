"""Training orchestration: data, model, optimiser, logging, checkpoints, resume."""

import csv
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from .config import config_to_dict, target_index, target_min_values, target_names
from .data import build_dataset, collate_samples, find_pairs, load_bytes
from .engine import StepContext, autocast_context, train_one_epoch, validate
from .evaluation import evaluate_split
from .inference import Predictor, load_checkpoint, make_runner
from .losses import SegmentationLoss
from .model import build_model
from .postprocess import prob_to_logit
from .transforms import build_eval_transform, build_train_transform
from .utils import (
    ModelEma,
    environment_info,
    resolve_amp_dtype,
    resolve_device,
    save_json,
    seed_everything,
    seed_worker,
)
from .visualize import comparison_grid

logger = logging.getLogger(__name__)

N_VIS_IMAGES = 8


def build_optimizer(model: nn.Module, cfg: DictConfig) -> torch.optim.Optimizer:
    """AdamW; encoder gets lr * encoder_lr_mult; no weight decay on biases and norm weights."""
    groups = model.param_groups() if hasattr(model, "param_groups") else {"decoder": list(model.parameters())}
    param_groups = []
    for name, params in groups.items():
        lr = cfg.optim.lr * (cfg.optim.encoder_lr_mult if name == "encoder" else 1.0)
        decay = [p for p in params if p.requires_grad and p.ndim > 1]
        no_decay = [p for p in params if p.requires_grad and p.ndim <= 1]
        param_groups.append({"params": decay, "lr": lr, "weight_decay": cfg.optim.weight_decay, "name": name})
        param_groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0, "name": f"{name}_no_wd"})
    return torch.optim.AdamW(param_groups)


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: DictConfig,
                    steps_per_epoch: int) -> torch.optim.lr_scheduler.LambdaLR:
    """Per-step linear warmup, then cosine decay to `min_lr_ratio * lr`."""
    total = max(1, cfg.train.epochs * steps_per_epoch)
    warmup = int(cfg.optim.warmup_epochs * steps_per_epoch)
    floor = float(cfg.optim.min_lr_ratio)
    start = float(cfg.optim.warmup_start_factor)

    def factor(step: int) -> float:
        if step < warmup:
            return start + (1.0 - start) * step / max(1, warmup)
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _build_loaders(cfg: DictConfig, data_root: Path,
                   device: torch.device) -> Tuple[DataLoader, DataLoader, torch.Generator]:
    train_samples = find_pairs(data_root / "train")
    val_samples = find_pairs(data_root / "val")
    cache = load_bytes(train_samples + val_samples) if cfg.data.cache_in_memory else None
    min_values = list(target_min_values(cfg).values())
    train_ds = build_dataset(cfg.data.dataset, samples=train_samples, transform=build_train_transform(cfg),
                             min_values=min_values, cache=cache)
    val_ds = build_dataset(cfg.data.dataset, samples=val_samples, transform=build_eval_transform(cfg),
                           min_values=min_values, keep_full_mask=True, cache=cache)
    workers = int(cfg.data.num_workers)
    common: Dict[str, Any] = {
        "batch_size": int(cfg.train.batch_size),
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "collate_fn": collate_samples,
        "worker_init_fn": seed_worker,
    }
    if workers > 0:
        common["prefetch_factor"] = 4
    generator = torch.Generator()
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, generator=generator, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    return train_loader, val_loader, generator


def _atomic_save(obj: Dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _write_history(history: List[Dict[str, float]], path: Path) -> None:
    if not history:
        return
    fields = list(history[0].keys())
    for row in history[1:]:
        fields += [k for k in row if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


@torch.no_grad()
def _log_images(writer: SummaryWriter, model: nn.Module, batch: Dict[str, Any], cfg: DictConfig,
                ctx: StepContext, epoch: int) -> None:
    model.eval()
    channel = target_index(cfg)
    images = batch["image"][:N_VIS_IMAGES].to(ctx.device)
    with autocast_context(ctx):
        logits = model(images).float()
    preds = logits[:, channel] > prob_to_logit(float(cfg.infer.threshold))
    gts = batch["target"][:N_VIS_IMAGES, channel] > 0.5
    grid = comparison_grid(images, gts, preds, cfg.data.mean, cfg.data.std)
    writer.add_image("val/image_gt_pred", grid, epoch)


def fit(cfg: DictConfig, data_root: Path, run_dir: Path, overwrite: bool = False) -> Dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    final_path, last_path, best_path = run_dir / "final_metrics.json", run_dir / "last.pt", run_dir / "best.pt"
    if final_path.exists() and not overwrite:
        raise FileExistsError(f"{run_dir} holds a finished run; pass --overwrite or another --run-name")
    seed_everything(int(cfg.seed), bool(cfg.train.deterministic))
    device = resolve_device("auto")
    amp_dtype = resolve_amp_dtype(str(cfg.train.amp), device)
    ctx = StepContext(device, amp_dtype, bool(cfg.train.channels_last) and device.type == "cuda")
    logger.info("Run dir %s | device %s | amp %s | env %s", run_dir, device, amp_dtype, environment_info())
    (run_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg), encoding="utf-8")

    train_loader, val_loader, generator = _build_loaders(cfg, data_root, device)
    vis_batch = collate_samples([val_loader.dataset[i] for i in range(N_VIS_IMAGES)])
    model = build_model(cfg).to(device)
    if ctx.channels_last:
        model = model.to(memory_format=torch.channels_last)
    criterion = SegmentationLoss(cfg).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, len(train_loader))
    scaler = torch.amp.GradScaler(device.type if device.type == "cuda" else "cpu", enabled=amp_dtype == torch.float16)
    ema: Optional[ModelEma] = ModelEma(model, float(cfg.train.ema_decay)) if cfg.train.ema_decay > 0 else None

    start_epoch, best_iou, best_epoch, global_step = 1, -1.0, 0, 0
    history: List[Dict[str, float]] = []
    if last_path.exists() and not overwrite:
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        if ema is not None and state.get("ema") is not None:
            ema.module.load_state_dict(state["ema"])
        start_epoch, global_step = state["epoch"] + 1, state["global_step"]
        best_iou, best_epoch, history = state["best_iou"], state["best_epoch"], state["history"]
        logger.info("Resumed from %s at epoch %d (best %.4f @ %d)", last_path, state["epoch"], best_iou, best_epoch)

    main_key = f"iou/{cfg.data.main_target}"
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))
    if start_epoch == 1:
        writer.add_text("config", "```\n" + OmegaConf.to_yaml(cfg) + "\n```", 0)
    started = time.time()
    for epoch in range(start_epoch, int(cfg.train.epochs) + 1):
        generator.manual_seed(int(cfg.seed) + epoch)
        t0 = time.time()
        train_stats = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, ctx, cfg,
                                      writer, global_step, ema)
        global_step = int(train_stats.pop("global_step"))
        eval_model = ema.module if ema is not None else model
        val_stats = validate(eval_model, val_loader, criterion, ctx, cfg, tta=bool(cfg.infer.tta_hflip))
        row: Dict[str, float] = {"epoch": epoch, "lr": optimizer.param_groups[-1]["lr"], "time_s": time.time() - t0}
        row.update({f"train_{k}": v for k, v in train_stats.items()})
        row.update({k if k.startswith(("iou/", "cross/")) else f"val_{k}": v for k, v in val_stats.items()})
        history.append(row)
        for key, value in row.items():
            if key != "epoch":
                writer.add_scalar(f"epoch/{key}", value, epoch)
        if cfg.train.image_log_every > 0 and (epoch % cfg.train.image_log_every == 0 or epoch == 1):
            _log_images(writer, eval_model, vis_batch, cfg, ctx, epoch)
        is_best = val_stats[main_key] > best_iou
        if is_best:
            best_iou, best_epoch = val_stats[main_key], epoch
            _atomic_save({"model": eval_model.state_dict(), "config": config_to_dict(cfg), "epoch": epoch,
                          "metrics": val_stats}, best_path)
        _atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                      "ema": None if ema is None else ema.module.state_dict(), "epoch": epoch,
                      "global_step": global_step, "best_iou": best_iou, "best_epoch": best_epoch,
                      "history": history, "config": config_to_dict(cfg)}, last_path)
        _write_history(history, run_dir / "metrics.csv")
        ious = " ".join(f"{n}={val_stats[f'iou/{n}']:.4f}" for n in target_names(cfg))
        logger.info("epoch %d/%d | train %.4f | val %.4f | IoU %s | %.0fs%s", epoch, cfg.train.epochs,
                    train_stats["loss"], val_stats["loss"], ious, row["time_s"], " *best*" if is_best else "")
    writer.close()
    best_row = next(r for r in history if r["epoch"] == best_epoch)
    final = {"run": run_dir.name, "best_epoch": best_epoch, "best_val_iou": best_iou,
             "main_target": cfg.data.main_target, "val_at_best": best_row, "epochs": int(cfg.train.epochs),
             "train_time_min_this_session": (time.time() - started) / 60,
             "params_m": sum(p.numel() for p in model.parameters()) / 1e6, "env": environment_info()}
    final["val_eval_fp32"] = _rescore_fp32(best_path, data_root, cfg, device)
    save_json(final, final_path)
    logger.info("Done: best %s = %.4f at epoch %d -> %s; fp32 inference pipeline: %s", main_key, best_iou,
                best_epoch, best_path, final["val_eval_fp32"])
    return final


def _rescore_fp32(best_path: Path, data_root: Path, cfg: DictConfig, device: torch.device) -> Dict[str, float]:
    """Score best.pt with the exact inference pipeline of evaluate.py (fp32, no autocast)."""
    model, model_cfg, _ = load_checkpoint(best_path, device)
    predictor = Predictor(make_runner("fp32", model, model_cfg, device), model_cfg)
    result = evaluate_split(predictor, data_root / "val", int(cfg.train.batch_size), int(cfg.data.num_workers))
    return dict(result["metrics"])  # type: ignore[arg-type]


__all__ = ["fit", "build_optimizer", "build_scheduler"]
