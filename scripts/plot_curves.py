"""Training curves and a summary table from the `metrics.csv` of several runs.

Example:
    python scripts/plot_curves.py results/runs/exp1_resnet34_256 results/runs/exp2_resnet34_384_aug \
        results/runs/exp3_convnext_small_384 results/runs/exp4_convnext_small_448_ema --out-dir results/figures
"""

import argparse
import logging
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+", help="run folders with metrics.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--target", default="majority", help="main target, used to pick the best epoch")
    return parser.parse_args()


def load(runs: List[Path]) -> List[pd.DataFrame]:
    frames = []
    for run in runs:
        df = pd.read_csv(run / "metrics.csv")
        df["run"] = run.name
        df.attrs["lovasz"] = float(OmegaConf.load(run / "config.yaml").loss.lovasz_weight) > 0
        frames.append(df)
    return frames


def plot(frames: List[pd.DataFrame], target: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    twin = None
    for df in frames:
        name = df["run"].iloc[0]
        line = axes[0].plot(df["epoch"], df["train_bce"] + df["train_dice"], label=name)[0]
        if df.attrs["lovasz"]:  # BCE + Dice + Lovasz: another scale, right axis
            twin = twin or axes[1].twinx()
            twin.plot(df["epoch"], df["val_loss"], "--", color=line.get_color(), label=f"{name} (right axis)")
            twin.legend(fontsize=7, loc="upper right")
        else:
            axes[1].plot(df["epoch"], df["val_loss"], color=line.get_color(), label=name)
        axes[2].plot(df["epoch"], df[f"iou/{target}"], color=line.get_color(), label=name)
    axes[0].set_title("train loss: BCE + Dice (mean over 3 targets)")
    axes[1].set_title("val loss (dashed, right axis: + 0.5 * Lovasz)")
    axes[2].set_title(f"val IoU, channel '{target}' vs GT rule '{target}', original size")
    low = min(df[f"iou/{target}"].min() for df in frames)
    high = max(df[f"iou/{target}"].max() for df in frames)
    axes[2].set_ylim(max(0.85, low - 0.005), high + 0.004)
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left" if ax is axes[1] else "best")
    fig.tight_layout()
    fig.savefig(out_dir / "curves.png", dpi=110)
    plt.close(fig)
    logger.info("Saved %s", out_dir / "curves.png")


def summary(frames: List[pd.DataFrame], target: str) -> str:
    iou_cols = [c for c in frames[0].columns if c.startswith("iou/")]
    header = "| run | best epoch | " + " | ".join(iou_cols) + " | min / epoch |"
    rows = [header, "|" + "---|" * (len(iou_cols) + 3)]
    for df in frames:
        best = df.loc[df[f"iou/{target}"].idxmax()]
        values = " | ".join(f"{best[c]:.4f}" for c in iou_cols)
        rows.append(f"| {best['run']} | {int(best['epoch'])} | {values} | {df['time_s'].median() / 60:.1f} |")
    return "\n".join(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()
    frames = load(args.runs)
    plot(frames, args.target, args.out_dir)
    table = summary(frames, args.target)
    (args.out_dir / "summary.md").write_text(table + "\n", encoding="utf-8")
    logger.info("\n%s", table)


if __name__ == "__main__":
    main()
