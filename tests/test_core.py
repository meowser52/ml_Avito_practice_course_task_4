"""Unit tests: IoU rule, file pairing, robust reading, model shapes, postprocessing, config."""

from pathlib import Path
from typing import List

import numpy as np
import pytest
import torch
from omegaconf import DictConfig
from omegaconf.errors import ReadonlyConfigError
from PIL import Image

from birdseg.config import load_config, target_index
from birdseg.data import BirdSegDataset, find_images, find_pairs, read_image, read_mask, resolve_images_dir
from birdseg.metrics import iou_score
from birdseg.model import INPUT_SKIP, NO_SKIP, _skip_plan, build_model
from birdseg.postprocess import logits_to_mask, prob_to_logit, to_png_array
from birdseg.transforms import build_eval_transform, build_train_transform

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_iou_rules() -> None:
    empty = np.zeros((4, 4), bool)
    full = np.ones((4, 4), bool)
    half = np.zeros((4, 4), bool)
    half[:2] = True
    assert iou_score(empty, empty) == 1.0
    assert iou_score(empty, full) == 0.0
    assert iou_score(full, empty) == 0.0
    assert iou_score(half, full) == pytest.approx(0.5)
    assert iou_score(torch.from_numpy(half), torch.from_numpy(full)) == pytest.approx(0.5)  # torch branch
    assert iou_score(torch.zeros(3, 3, dtype=torch.bool), np.zeros((3, 3), bool)) == 1.0  # mixed inputs
    with pytest.raises(ValueError):
        iou_score(np.zeros((2, 2), bool), np.zeros((3, 3), bool))


def _save(arr: np.ndarray, path: Path, mode: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(arr)
    if mode:
        img = img.convert(mode)
    img.save(path)


def test_read_image_and_mask_modes(tmp_path: Path) -> None:
    gray = (np.arange(30 * 20) % 256).astype(np.uint8).reshape(30, 20)
    _save(gray, tmp_path / "gray.png")
    assert read_image(tmp_path / "gray.png").shape == (30, 20, 3)
    mask = np.zeros((30, 20), np.uint8)
    mask[5:10] = 255
    _save(np.stack([mask, np.full_like(mask, 7)], -1), tmp_path / "la.png")  # LA: first channel
    assert np.array_equal(read_mask(tmp_path / "la.png"), mask)
    _save(np.stack([mask, mask * 0, mask * 0], -1), tmp_path / "rgb.png")
    assert np.array_equal(read_mask(tmp_path / "rgb.png"), mask)
    _save(mask, tmp_path / "bilevel.png", mode="1")
    assert np.array_equal(read_mask(tmp_path / "bilevel.png"), mask)


def test_pairing_by_relative_path(tmp_path: Path) -> None:
    img = np.zeros((8, 8, 3), np.uint8)
    m = np.zeros((8, 8), np.uint8)
    _save(img, tmp_path / "train/images/001.A/a.jpg")
    _save(img, tmp_path / "train/images/002.B/b.JPEG")
    _save(img, tmp_path / "train/images/002.B/orphan.png")
    _save(m, tmp_path / "train/gt/001.A/a.png")
    _save(m, tmp_path / "train/gt/002.B/b.png")
    pairs = find_pairs(tmp_path / "train")
    assert [p.key for p in pairs] == ["001.A/a", "002.B/b"]
    assert resolve_images_dir(tmp_path / "train") == tmp_path / "train/images"
    assert len(find_images(tmp_path / "train/images")) == 3


@pytest.fixture(scope="module")
def tiny_cfg() -> DictConfig:
    return load_config(CONFIGS / "exp3_convnext_small_384.yaml",
                       ["model.encoder=resnet18", "model.pretrained=false", "data.image_size=64"])


def test_config_inheritance_and_overrides(tiny_cfg: DictConfig) -> None:
    assert tiny_cfg.name == "exp3_convnext_small_384"
    assert tiny_cfg.model.encoder == "resnet18"
    assert tiny_cfg.train.epochs == 40
    assert target_index(tiny_cfg) == 1
    with pytest.raises(ReadonlyConfigError):
        tiny_cfg.train.epochs = 1


def test_dataset_targets(tmp_path: Path, tiny_cfg: DictConfig) -> None:
    img = np.random.default_rng(0).integers(0, 255, (50, 70, 3), dtype=np.uint8)
    soft = np.zeros((50, 70), np.uint8)
    soft[10:40, 10:60] = 51
    soft[15:35, 15:55] = 153
    soft[20:30, 20:50] = 255
    _save(img, tmp_path / "val/images/x/a.jpg")
    _save(soft, tmp_path / "val/gt/x/a.png")
    pairs = find_pairs(tmp_path / "val")
    ds = BirdSegDataset(pairs, build_eval_transform(tiny_cfg), [1, 128, 255], keep_full_mask=True)
    item = ds[0]
    assert item["image"].shape == (3, 64, 64)
    assert item["target"].shape == (3, 64, 64)
    assert item["size"] == (50, 70)
    sums = item["target"].sum(dim=(1, 2))
    assert sums[0] > sums[1] > sums[2] > 0  # nested binarisations
    train_ds = BirdSegDataset(pairs, build_train_transform(tiny_cfg), [1, 128, 255])
    assert train_ds[0]["target"].shape == (3, 64, 64)


@pytest.mark.parametrize("reductions,input_skip,expected", [
    ([2, 4, 8, 16, 32], False, [3, 2, 1, 0, NO_SKIP]),
    ([4, 8, 16, 32], True, [2, 1, 0, NO_SKIP, INPUT_SKIP]),
])
def test_skip_plan(reductions: List[int], input_skip: bool, expected: List[int]) -> None:
    assert _skip_plan(reductions, input_skip) == expected


def test_unet_shapes(tiny_cfg: DictConfig) -> None:
    model = build_model(tiny_cfg).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 3, 64, 64)


def test_postprocess_to_original_size() -> None:
    logits = torch.zeros(1, 32, 32)
    logits[0, 8:24, 8:24] = 5.0
    mask = logits_to_mask(logits[0], (75, 50))
    assert mask.shape == (75, 50) and mask.dtype == torch.bool
    png = to_png_array(mask)
    assert set(np.unique(png)) <= {0, 255}
    assert prob_to_logit(0.5) == 0.0
