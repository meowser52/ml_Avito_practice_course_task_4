"""Figure with typical and worst validation predictions (image | GT | prediction).

Uses the per-image IoU saved by `evaluate.py --out` and the masks saved by `--save-preds`.

Example:
    python scripts/show_examples.py --data-root data --split val --metrics results/val_metrics.json \
        --pred-dir predictions/val --out results/figures/examples.png
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `birdseg`
from birdseg.data import IMAGE_EXTENSIONS, list_files, read_binary_mask, read_image, read_mask  # noqa: E402

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--metrics", type=Path, required=True, help="JSON written by evaluate.py --out")
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--rule", default="majority", help="GT rule to show (its min value is read from --metrics)")
    parser.add_argument("--n-typical", type=int, default=4)
    parser.add_argument("--n-worst", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results/figures/examples.png"))
    return parser.parse_args()


def tint(image: np.ndarray, mask: np.ndarray, color: List[int]) -> np.ndarray:
    out = image.astype(np.float32)
    out[mask] = 0.5 * out[mask] + 0.5 * np.array(color, np.float32)
    return out.astype(np.uint8)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    metrics = json.loads(args.metrics.read_text())
    per_image = metrics["per_image"]
    gt_min_value = int(metrics["gt_rules"][args.rule])
    per_image.sort(key=lambda r: r[args.rule])
    rng = np.random.default_rng(args.seed)
    typical = [per_image[i] for i in sorted(rng.choice(len(per_image), args.n_typical, replace=False))]
    chosen = [("typical", r) for r in typical] + [("worst", r) for r in per_image[:args.n_worst]]
    images = list_files(args.data_root / args.split / "images", IMAGE_EXTENSIONS)
    fig, axes = plt.subplots(len(chosen), 3, figsize=(9, 3 * len(chosen)))
    for row, (kind, record) in zip(axes, chosen, strict=True):
        key = record["key"]
        image = read_image(images[key])
        gt = read_mask(args.data_root / args.split / "gt" / f"{key}.png") >= gt_min_value
        pred = read_binary_mask(args.pred_dir / f"{key}.png")
        panels = [image, tint(image, gt, [0, 255, 0]), tint(image, pred, [255, 0, 0])]
        titles = [f"{kind}: {key.split('/')[-1]}", "GT", f"prediction, IoU={record[args.rule]:.3f}"]
        for ax, panel, title in zip(row, panels, titles, strict=True):
            ax.imshow(panel)
            ax.set_title(title, fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=100)
    logger.info("Saved %s", args.out)


if __name__ == "__main__":
    main()
