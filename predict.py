"""Predict binary PNG masks (0 = background, 255 = bird) for a folder of images.

The relative path of every image is kept: <input-dir>/<bird>/<name>.jpg -> <output-dir>/<bird>/<name>.png,
and every mask has the size of its image. If <input-dir> contains an `images/` folder (a split folder),
that folder is used.

Example:
    python predict.py --checkpoint weights/best.pt --input-dir data/test/images --output-dir predictions/test
    python predict.py ... --device cuda --backend fp16_cudagraphs     # accelerated GPU inference
"""

import argparse
import logging
from pathlib import Path

from birdseg.inference import add_inference_args, build_predictor, load_checkpoint, predict_folder
from birdseg.utils import resolve_device, setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    add_inference_args(parser)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    device = resolve_device(args.device)
    model, cfg, _ = load_checkpoint(args.checkpoint, device)
    predictor = build_predictor(args, model, cfg, device)
    batch_size = args.batch_size or int(cfg.infer.batch_size)
    predict_folder(predictor, args.input_dir, args.output_dir, batch_size, args.num_workers)


if __name__ == "__main__":
    main()
