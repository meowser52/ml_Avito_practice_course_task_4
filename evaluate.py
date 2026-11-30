"""Mean IoU on a labelled split, or between a folder of predicted masks and a folder of GT masks.

Examples:
    # checkpoint on data/val (plain fp32 PyTorch by default)
    python evaluate.py --checkpoint weights/best.pt --data-root data --split val
    # already saved predictions (e.g. from predict.py) vs ground truth
    python evaluate.py --pred-dir predictions/val --gt-dir data/val/gt

GT masks are soft (0/51/102/153/204/255). The main rule: a pixel is bird if its value >= 128.
Checkpoint mode scores the predicted channel against every rule (`iou/<channel>_vs_gt_<rule>`);
folder mode uses `--gt-min-value`.
"""

import argparse
import json
import logging
from pathlib import Path

from birdseg.evaluation import evaluate_folders, evaluate_split
from birdseg.inference import add_inference_args, build_predictor, load_checkpoint
from birdseg.utils import resolve_device, save_json, setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--split", default="val")
    add_inference_args(parser)
    parser.add_argument("--save-preds", type=Path, default=None, help="also write the predicted PNG masks here")
    parser.add_argument("--pred-dir", type=Path)
    parser.add_argument("--gt-dir", type=Path)
    parser.add_argument("--gt-min-value", type=int, nargs="+", default=[128],
                        help="folder mode: GT pixel is bird if value >= this (several values allowed)")
    parser.add_argument("--out", type=Path, default=None, help="write the metrics JSON here")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    if args.pred_dir is not None:
        if args.gt_dir is None:
            raise SystemExit("--pred-dir needs --gt-dir")
        result = evaluate_folders(args.pred_dir, args.gt_dir, args.gt_min_value)
    else:
        if args.checkpoint is None or args.data_root is None:
            raise SystemExit("give --checkpoint and --data-root, or --pred-dir and --gt-dir")
        device = resolve_device(args.device)
        model, cfg, _ = load_checkpoint(args.checkpoint, device)
        predictor = build_predictor(args, model, cfg, device)
        batch_size = args.batch_size or int(cfg.infer.batch_size)
        result = evaluate_split(predictor, args.data_root / args.split, batch_size, args.num_workers,
                                save_dir=args.save_preds)
        result.update({"checkpoint": str(args.checkpoint), "split": args.split, "backend": args.backend,
                       "device": str(device)})
    summary = {k: v for k, v in result.items() if k != "per_image"}
    logger.info("Result:\n%s", json.dumps(summary, indent=2, ensure_ascii=False))
    if args.out is not None:
        save_json(result, args.out)


if __name__ == "__main__":
    main()
