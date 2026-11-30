"""Plain PyTorch inference vs an accelerated variant: same model, device and images.

Timed region (per batch): host->device copy, network, bilinear upsampling of the logits to the
original image size, threshold, device->host copy of the binary masks. JPEG decoding and resizing
are done once beforehand because they are identical for every variant. Every variant is warmed up
first, variants alternate across repeats, and the GPU is synchronised before each clock reading.

Examples:
    python benchmark.py --checkpoint weights/best.pt --data-root data                 # fp32 vs fp16 on GPU
    python benchmark.py --checkpoint weights/best.pt --data-root data --device cpu    # fp32 vs ONNX Runtime
"""

import argparse
import json
import logging
import platform
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from omegaconf import DictConfig

from birdseg.config import target_index, target_min_values
from birdseg.data import build_dataset, find_pairs, sizes_of
from birdseg.inference import Predictor, load_checkpoint, make_loader, make_runner
from birdseg.metrics import iou_score
from birdseg.transforms import build_eval_transform
from birdseg.utils import environment_info, resolve_device, save_json, setup_logging

logger = logging.getLogger(__name__)

DEFAULT_BACKENDS = {"cuda": ["fp32", "fp16"], "mps": ["fp32", "fp16"], "cpu": ["fp32", "onnx"]}
Batch = Tuple[torch.Tensor, List[Tuple[int, int]], List[np.ndarray]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backends", nargs="+", default=None, help="first one is the reference")
    parser.add_argument("--num-images", type=int, default=0, help="0 = whole split")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=20, help="warm-up batches per variant")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for torch and ONNX Runtime")
    parser.add_argument("--num-workers", type=int, default=4, help="workers that decode images before timing")
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if platform.system() == "Darwin":
        brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        return f"{brand.stdout.strip()} ({device.type})"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return f"{line.split(':', 1)[1].strip()} ({device.type})"
    return platform.processor() or device.type


def precision_flags() -> Dict[str, object]:
    """What 'fp32' means on this machine (cuDNN convs may use TF32 on Ampere) + library versions."""
    flags: Dict[str, object] = {"cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                                "matmul_precision": torch.get_float32_matmul_precision()}
    try:
        import onnxruntime

        flags["onnxruntime"] = onnxruntime.__version__
    except ImportError:
        flags["onnxruntime"] = None
    return flags


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def preload(cfg: DictConfig, split_dir: Path, num_images: int, batch_size: int, num_workers: int) -> List[Batch]:
    """Decode and resize every image once (DataLoader workers), keep batches in RAM."""
    samples = find_pairs(split_dir)
    if num_images > 0:
        samples = samples[:num_images]
    dataset = build_dataset(cfg.data.dataset, samples=samples, transform=build_eval_transform(cfg), min_values=[],
                            keep_full_mask=True)
    batches = []
    for chunk in make_loader(dataset, batch_size, num_workers, pin_memory=False):
        # copies: tensors from workers live in shared memory, and on Linux each one keeps a file
        # descriptor open while referenced (thousands of kept batches would exceed `ulimit -n`)
        gts = [m.numpy().copy() for m in chunk["full_mask"]]
        batches.append((chunk["image"].clone(), sizes_of(chunk), gts))
    return batches


def timed_pass(predictor: Predictor, batches: List[Batch], device: torch.device) -> Tuple[float, List[np.ndarray]]:
    masks: List[np.ndarray] = []
    synchronize(device)
    start = time.perf_counter()
    for images, sizes, _ in batches:
        masks.extend(m.cpu().numpy() for m in predictor(images, sizes))
    synchronize(device)
    return time.perf_counter() - start, masks


def main() -> None:
    setup_logging()
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    backends = args.backends or DEFAULT_BACKENDS[device.type]
    model, cfg, _ = load_checkpoint(args.checkpoint, device)
    batches = preload(cfg, args.data_root / args.split, args.num_images, args.batch_size, args.num_workers)
    n_images = sum(len(b[1]) for b in batches)
    predictors = {b: Predictor(make_runner(b, model, cfg, device), cfg) for b in backends}
    wrong = {b: str(p.device) for b, p in predictors.items() if p.device.type != device.type}
    if wrong:
        raise ValueError(f"All variants must run on {device}; got {wrong}")
    # every batch shape is seen before timing (the last batch may be smaller): cuDNN autotuning,
    # MPSGraph and torch.compile specialisation never fall into the timed passes
    warmup_batches = [batches[i % len(batches)] for i in range(args.warmup)] + [batches[-1]]
    for name, predictor in predictors.items():
        logger.info("Warm-up %s (%d batches)", name, len(warmup_batches))
        for images, sizes, _ in warmup_batches:
            [m.cpu() for m in predictor(images, sizes)]
        synchronize(device)

    seconds: Dict[str, List[float]] = {b: [] for b in backends}
    masks: Dict[str, List[np.ndarray]] = {}
    for repeat in range(args.repeats):
        order = backends if repeat % 2 == 0 else list(reversed(backends))
        for name in order:
            elapsed, pred = timed_pass(predictors[name], batches, device)
            seconds[name].append(elapsed)
            masks.setdefault(name, pred)
            logger.info("repeat %d %-12s %.2f ms/image", repeat, name, 1000 * elapsed / n_images)

    gts = [gt for _, _, batch_gts in batches for gt in batch_gts]
    rules = target_min_values(cfg)
    main_rule = cfg.data.main_target
    reference = backends[0]
    results: Dict[str, Dict[str, float]] = {}
    for name in backends:
        per_rep = np.array(seconds[name]) * 1000 / n_images
        ious = {rule: float(np.mean([iou_score(p, g >= v) for p, g in zip(masks[name], gts, strict=True)]))
                for rule, v in rules.items()}
        agreement = float(np.mean([iou_score(p, q) for p, q in zip(masks[name], masks[reference], strict=True)]))
        results[name] = {"ms_per_image": float(per_rep.mean()), "ms_per_image_std": float(per_rep.std()),
                         "ms_per_image_median": float(np.median(per_rep)),
                         "ms_per_image_runs": per_rep.round(3).tolist(), "iou": ious[main_rule],
                         "iou_all_rules": ious, "mask_iou_vs_reference": agreement}
    for name in backends:
        results[name]["speedup_vs_reference"] = results[reference]["ms_per_image"] / results[name]["ms_per_image"]
        results[name]["iou_delta_vs_reference"] = results[name]["iou"] - results[reference]["iou"]

    report = {"device": device_name(device), "device_type": device.type, "n_images": n_images,
              "batch_size": args.batch_size, "repeats": args.repeats, "warmup_batches": args.warmup,
              "threads": torch.get_num_threads(), "target": main_rule, "target_channel": target_index(cfg),
              "tta": bool(cfg.infer.tta_hflip), "reference": reference, "results": results,
              "checkpoint": str(args.checkpoint), "precision_flags": precision_flags(), "env": environment_info()}
    lines = [f"| variant | ms / image | speed-up | IoU | ΔIoU vs {reference} |", "|---|---|---|---|---|"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['ms_per_image']:.2f} ± {r['ms_per_image_std']:.2f} | "
                     f"{r['speedup_vs_reference']:.2f}x | {r['iou']:.4f} | {r['iou_delta_vs_reference']:+.4f} |")
    logger.info("%s, %d images, batch %d:\n%s", report["device"], n_images, args.batch_size, "\n".join(lines))
    if args.out is not None:
        save_json(report, args.out)
        logger.info("Saved %s", args.out)
    logger.debug(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
