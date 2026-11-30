"""Train the U-Net on <data-root>/train, validate on <data-root>/val, keep the best checkpoint.

Example:
    python train.py --config configs/exp3_convnext_small_384.yaml --data-root data --runs-dir runs
    python train.py --config configs/exp1_resnet34_256.yaml --data-root data train.epochs=2  # overrides

An unfinished run with the same name is resumed from <runs-dir>/<name>/last.pt.
"""

import argparse
import logging
import time
from pathlib import Path

from birdseg.config import load_config
from birdseg.trainer import fit
from birdseg.utils import setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="experiment YAML")
    parser.add_argument("--data-root", type=Path, required=True, help="folder with train/ and val/")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"), help="where run folders are created")
    parser.add_argument("--run-name", default=None, help="run folder name (default: `name` from the config)")
    parser.add_argument("--overwrite", action="store_true",
                        help="start from scratch; an existing run folder is renamed to <name>_old_<time>")
    parser.add_argument("overrides", nargs="*", help="OmegaConf dot-list overrides, e.g. train.epochs=5")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    run_dir = args.runs_dir / (args.run_name or cfg.name)
    if args.overwrite and run_dir.exists():  # keep the old run, out of the way
        old_dir = run_dir.with_name(f"{run_dir.name}_old_{time.strftime('%Y%m%d_%H%M%S')}")
        run_dir.rename(old_dir)
    setup_logging(run_dir / "train.log")
    logger.info("Config %s, overrides %s", args.config, args.overrides)
    fit(cfg, args.data_root, run_dir, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
