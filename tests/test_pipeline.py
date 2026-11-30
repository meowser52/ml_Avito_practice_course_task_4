"""End-to-end tests of the graded path on a tiny ConvNeXt U-Net (CPU, random weights).

checkpoint save/load -> predict_folder (relative paths, original size, 0/255 PNG) ->
evaluate_folders == evaluate_split; ONNX Runtime vs PyTorch parity; loss sanity.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import DictConfig
from PIL import Image

from birdseg.config import config_to_dict, load_config
from birdseg.evaluation import evaluate_folders, evaluate_split, metric_key
from birdseg.inference import Predictor, load_checkpoint, make_runner, predict_folder
from birdseg.losses import SegmentationLoss
from birdseg.model import INPUT_SKIP, NO_SKIP, build_model

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SIZE = 64


@pytest.fixture(scope="module")
def cfg() -> DictConfig:
    # exp4-like model: stride-4 encoder (no stride-2 skip), full-resolution input skip, scSE attention
    return load_config(CONFIGS / "exp4_convnext_small_448_ema.yaml",
                       ["model.encoder=convnext_atto", "model.pretrained=false", f"data.image_size={SIZE}",
                        "model.drop_path_rate=0.0", "data.num_workers=0"])


@pytest.fixture(scope="module")
def checkpoint(cfg: DictConfig, tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.manual_seed(0)
    model = build_model(cfg)
    path = tmp_path_factory.mktemp("ckpt") / "best.pt"
    torch.save({"model": model.state_dict(), "config": config_to_dict(cfg), "epoch": 1, "metrics": {}}, path)
    return path


def _write_split(root: Path) -> None:
    """Images of odd sizes and modes (RGB .jpg, grayscale .JPEG, RGBA .png) with soft masks."""
    rng = np.random.default_rng(0)
    specs = [("001.A/a", ".jpg", "RGB", (37, 53)), ("001.A/b", ".JPEG", "L", (64, 40)),
             ("002.B/c", ".png", "RGBA", (50, 71))]
    for key, ext, mode, (h, w) in specs:
        img = Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).convert(mode)
        mask = np.zeros((h, w), np.uint8)
        mask[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = 153
        mask[h // 3: 2 * h // 3, w // 3: 2 * w // 3] = 255
        for folder, obj, suffix in (("images", img, ext), ("gt", Image.fromarray(mask), ".png")):
            path = root / folder / f"{key}{suffix}"
            path.parent.mkdir(parents=True, exist_ok=True)
            obj.save(path)


def test_skip_plan_of_exp4_like_model(cfg: DictConfig) -> None:
    model = build_model(cfg)
    assert model.skip_plan == [2, 1, 0, NO_SKIP, INPUT_SKIP]
    assert model(torch.randn(1, 3, SIZE, SIZE)).shape == (1, 3, SIZE, SIZE)


def test_predict_and_evaluate_roundtrip(checkpoint: Path, tmp_path: Path) -> None:
    split = tmp_path / "val"
    _write_split(split)
    model, cfg, _ = load_checkpoint(checkpoint, torch.device("cpu"))
    predictor = Predictor(make_runner("fp32", model, cfg, torch.device("cpu")), cfg)
    out = tmp_path / "pred"
    assert predict_folder(predictor, split, out, batch_size=2, num_workers=0) == 3  # split dir -> images/
    for image_path in (p for p in (split / "images").rglob("*") if p.is_file()):  # bird folders contain dots
        key = image_path.relative_to(split / "images").with_suffix("")
        mask = Image.open(out / f"{key}.png")
        assert mask.mode == "L"
        assert mask.size == Image.open(image_path).size
        assert set(np.unique(np.asarray(mask))) <= {0, 255}
    from_split = evaluate_split(predictor, split, batch_size=2, num_workers=0)
    from_folders = evaluate_folders(out, split / "gt", min_values=[128])
    assert from_folders["n_missing"] == 0
    assert from_folders["metrics"]["iou/pred_vs_gt>=128"] == pytest.approx(
        from_split["metrics"][metric_key("majority", "majority")])


def test_onnx_matches_pytorch(checkpoint: Path) -> None:
    pytest.importorskip("onnxruntime")
    model, cfg, _ = load_checkpoint(checkpoint, torch.device("cpu"))
    images = torch.randn(2, 3, SIZE, SIZE)
    reference = make_runner("fp32", model, cfg, torch.device("cpu"))(images)
    onnx = make_runner("onnx", model, cfg, torch.device("cpu"))(images)
    assert torch.allclose(reference, onnx, atol=1e-3)


def test_loss_decreases_towards_perfect_prediction(cfg: DictConfig) -> None:
    criterion = SegmentationLoss(load_config(CONFIGS / "exp4_convnext_small_448_ema.yaml"))
    targets = torch.zeros(2, 3, 16, 16)
    targets[:, :, 4:12, 4:12] = 1.0
    good, _ = criterion(targets * 20 - 10, targets)
    bad, parts = criterion(torch.zeros_like(targets), targets)
    assert set(parts) == {"bce", "dice", "lovasz"}
    assert torch.isfinite(bad) and good < bad
