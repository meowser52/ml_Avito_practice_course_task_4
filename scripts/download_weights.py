"""Download the released checkpoint, check its SHA-256 and that it loads.

Example:
    python scripts/download_weights.py                                # url/path/sha256 from configs/weights.yaml
    python scripts/download_weights.py --url <URL> --out weights/best.pt
"""

import argparse
import hashlib
import logging
import shutil
import urllib.request
from pathlib import Path
from typing import Optional

import torch
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = REPO_ROOT / "configs" / "weights.yaml"


def sha256sum(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, out: Path, expected_sha256: Optional[str]) -> None:
    if out.exists() and expected_sha256 and sha256sum(out) == expected_sha256:
        logger.info("%s is already downloaded", out)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    logger.info("Downloading %s -> %s", url, out)
    with urllib.request.urlopen(url) as response, open(tmp, "wb") as fh:
        shutil.copyfileobj(response, fh, length=1 << 20)
    digest = sha256sum(tmp)
    if expected_sha256 and digest != expected_sha256:
        tmp.unlink()
        raise RuntimeError(f"SHA-256 mismatch: got {digest}, expected {expected_sha256}")
    checkpoint = torch.load(tmp, map_location="cpu", weights_only=True)  # fails on an HTML page etc.
    if "model" not in checkpoint or "config" not in checkpoint:
        tmp.unlink()
        raise RuntimeError("Downloaded file is not a birdseg checkpoint")
    tmp.replace(out)
    logger.info("Saved %s (%.1f MB, sha256 %s)", out, out.stat().st_size / 2**20, digest)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC, help="YAML with `url`, `path` and `sha256`")
    parser.add_argument("--url", default=None, help="download this URL instead of the one in --spec")
    parser.add_argument("--out", type=Path, default=None, help="target file (required with --url)")
    args = parser.parse_args()
    if args.url is not None:
        if args.out is None:
            parser.error("--url needs --out")
        download(args.url, args.out, expected_sha256=None)
        return
    if not args.spec.exists():
        parser.error(f"{args.spec} not found: pass --url and --out, or restore configs/weights.yaml")
    spec = OmegaConf.load(args.spec)
    out = args.out or REPO_ROOT / str(spec.path)
    download(str(spec.url), out, expected_sha256=str(spec.sha256))


if __name__ == "__main__":
    main()
