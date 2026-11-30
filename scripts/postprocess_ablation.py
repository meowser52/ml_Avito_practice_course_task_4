"""How val IoU changes with each postprocessing step (answers.md, question 4).

Variants, all on the same fp32 logits of the checkpoint:
  full          bilinear upsampling of logits to the original size, sigmoid > threshold (the pipeline)
  thr=<t>       the same with another probability threshold
  nearest_mask  threshold at network resolution, then nearest upsampling of the binary mask
  no_resize     mask kept at network resolution, compared with GT resized to it (a different metric!)
  soft          no threshold: soft IoU sum(p*g) / sum(p + g - p*g) with probabilities p
  tta_hflip     full pipeline + horizontal-flip test-time augmentation
  largest_cc    full pipeline + keep only the largest connected component (needs scipy)

Example:
    python scripts/postprocess_ablation.py --checkpoint weights/best.pt --data-root data \
        --out results/postprocess_ablation.json
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `birdseg`
from birdseg.config import target_index  # noqa: E402
from birdseg.data import BirdSegDataset, find_pairs, sizes_of  # noqa: E402
from birdseg.inference import load_checkpoint, make_loader  # noqa: E402
from birdseg.metrics import IoUMeter, iou_score  # noqa: E402
from birdseg.postprocess import flip_tta, prob_to_logit, upsample_logits  # noqa: E402
from birdseg.transforms import build_eval_transform  # noqa: E402
from birdseg.utils import resolve_device, save_json, setup_logging  # noqa: E402

logger = logging.getLogger(__name__)
THRESHOLDS = (0.3, 0.4, 0.6, 0.7)


def largest_component(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    labels, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, labels, index=range(1, n + 1))
    return labels == (int(np.argmax(sizes)) + 1)


@torch.no_grad()
def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    device = resolve_device(args.device)
    model, cfg, _ = load_checkpoint(args.checkpoint, device)
    channel = target_index(cfg)
    min_value = int(cfg.data.targets[channel].min_value)
    size = int(cfg.data.image_size)
    try:
        import scipy  # noqa: F401
        use_cc = True
    except ImportError:
        use_cc = False
        logger.warning("scipy is not installed: largest_cc is skipped")
    dataset = BirdSegDataset(find_pairs(args.data_root / args.split), build_eval_transform(cfg), [],
                             keep_full_mask=True)
    meter = IoUMeter()
    for batch in make_loader(dataset, args.batch_size, args.num_workers):
        images = batch["image"].to(device)
        logits = model(images).float()[:, channel]
        logits_tta = flip_tta(model, images).float()[:, channel]
        for i, (gt_full, hw) in enumerate(zip(batch["full_mask"], sizes_of(batch), strict=True)):
            gt = gt_full.to(device) >= min_value
            up = upsample_logits(logits[i][None], hw)[0]
            meter.update("full", iou_score(up > 0, gt))
            for t in THRESHOLDS:
                meter.update(f"thr={t}", iou_score(up > prob_to_logit(t), gt))
            low = logits[i] > 0
            nearest = F.interpolate(low[None, None].float(), size=hw, mode="nearest")[0, 0] > 0.5
            meter.update("nearest_mask", iou_score(nearest, gt))
            gt_low = F.interpolate(gt[None, None].float(), size=(size, size), mode="nearest")[0, 0] > 0.5
            meter.update("no_resize", iou_score(low, gt_low))
            prob, g = torch.sigmoid(up), gt.float()
            inter = (prob * g).sum()
            meter.update("soft", float(inter / (prob.sum() + g.sum() - inter).clamp_min(1e-6)))
            meter.update("tta_hflip", iou_score(upsample_logits(logits_tta[i][None], hw)[0] > 0, gt))
            if use_cc:
                cc = largest_component((up > 0).cpu().numpy())
                meter.update("largest_cc", iou_score(cc, gt.cpu().numpy()))
    summary: Dict[str, float] = meter.summary()
    order: List[str] = ["full", *[f"thr={t}" for t in THRESHOLDS], "nearest_mask", "no_resize", "soft", "tta_hflip",
                        "largest_cc"]
    lines = ["| variant | mean IoU | Δ vs full |", "|---|---|---|"]
    for name in order:
        if name in summary:
            lines.append(f"| {name} | {summary[name]:.4f} | {summary[name] - summary['full']:+.4f} |")
    logger.info("%s, %d images, GT rule >= %d:\n%s", args.split, meter.count("full"), min_value, "\n".join(lines))
    if args.out is not None:
        save_json({"n_images": meter.count("full"), "gt_min_value": min_value, "metrics": summary}, args.out)


if __name__ == "__main__":
    main()
