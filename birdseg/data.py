"""File discovery, robust image/mask reading and the segmentation Dataset."""

import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
MASK_EXTENSIONS = (".png",)

Source = Union[Path, bytes]
JointTransform = Callable[..., object]
DATASET_REGISTRY: Dict[str, Type[Dataset]] = {}


@dataclass(frozen=True)
class Sample:
    """`key` is the path relative to the images root, without extension (posix style)."""

    key: str
    image_path: Path
    mask_path: Optional[Path] = None


def list_files(root: Path, extensions: Sequence[str]) -> Dict[str, Path]:
    """Map `relative/path/without/ext` -> file, for files with the given (case-insensitive) extensions."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")
    found: Dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in extensions or path.name.startswith("."):
            continue
        key = path.relative_to(root).with_suffix("").as_posix()
        if key in found:
            logger.warning("Duplicate key %s: keeping %s, ignoring %s", key, found[key].name, path.name)
            continue
        found[key] = path
    return found


def resolve_images_dir(path: Path) -> Path:
    """Accept either an images folder or a split folder that contains `images/`."""
    path = Path(path)
    if (path / "images").is_dir():
        return path / "images"
    return path


def find_pairs(split_dir: Path) -> List[Sample]:
    """Pair `images/<bird>/<name>.<jpg|jpeg|png>` with `gt/<bird>/<name>.png`."""
    split_dir = Path(split_dir)
    images = list_files(split_dir / "images", IMAGE_EXTENSIONS)
    masks = list_files(split_dir / "gt", MASK_EXTENSIONS)
    keys = sorted(images.keys() & masks.keys())
    if len(images) != len(keys):
        logger.warning("%s: %d images without a mask are skipped", split_dir, len(images) - len(keys))
    if len(masks) != len(keys):
        logger.warning("%s: %d masks without an image are skipped", split_dir, len(masks) - len(keys))
    if not keys:
        raise RuntimeError(f"No image/mask pairs found in {split_dir}")
    logger.info("%s: %d image/mask pairs", split_dir, len(keys))
    return [Sample(key=k, image_path=images[k], mask_path=masks[k]) for k in keys]


def find_images(images_dir: Path) -> List[Sample]:
    images = list_files(images_dir, IMAGE_EXTENSIONS)
    if not images:
        raise RuntimeError(f"No images ({', '.join(IMAGE_EXTENSIONS)}) found in {images_dir}")
    return [Sample(key=k, image_path=p) for k, p in sorted(images.items())]


def _open(source: Source) -> Image.Image:
    return Image.open(io.BytesIO(source) if isinstance(source, bytes) else source)


def read_image(source: Source) -> np.ndarray:
    """Any PIL mode (L, LA, P, RGBA, CMYK, I;16 ...) -> HxWx3 uint8 RGB."""
    with _open(source) as img:
        if img.mode in ("I", "I;16", "I;16B", "I;16L", "F"):
            arr = np.asarray(img, dtype=np.float32)
            scale = 255.0 / max(float(arr.max()), 1.0) if arr.max() > 255 else 1.0
            img = Image.fromarray(np.clip(arr * scale, 0, 255).astype(np.uint8))
        return np.asarray(img.convert("RGB"), dtype=np.uint8).copy()


def read_mask(source: Source) -> np.ndarray:
    """Mask -> HxW uint8. Multi-channel files: first channel; palette files: first RGB channel."""
    with _open(source) as img:
        if img.mode == "1":
            img = img.convert("L")
        elif img.mode in ("P", "PA"):
            img = img.convert("RGBA")
        arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255)
    return np.array(arr, dtype=np.uint8, copy=True)


def load_bytes(samples: Sequence[Sample]) -> Dict[Path, bytes]:
    """Read every file of the samples into RAM (avoids slow shared disks during training)."""
    cache: Dict[Path, bytes] = {}
    for sample in samples:
        for path in (sample.image_path, sample.mask_path):
            if path is not None:
                cache[path] = path.read_bytes()
    logger.info("Cached %d files (%.1f MB) in memory", len(cache), sum(map(len, cache.values())) / 2**20)
    return cache


def _plain(tensor: object) -> torch.Tensor:
    """Drop the tv_tensors subclass so batching/pinning sees a regular tensor."""
    assert isinstance(tensor, torch.Tensor)
    return tensor.as_subclass(torch.Tensor)


def make_targets(mask: torch.Tensor, min_values: Sequence[int]) -> torch.Tensor:
    """uint8 mask (..., H, W) -> float targets (C, H, W): channel c is `mask >= min_values[c]`."""
    mask = mask.reshape(mask.shape[-2:])
    return torch.stack([(mask >= v) for v in min_values]).float()


def register_dataset(name: str) -> Callable[[Type[Dataset]], Type[Dataset]]:
    def decorator(cls: Type[Dataset]) -> Type[Dataset]:
        if name in DATASET_REGISTRY:
            raise KeyError(f"Dataset {name!r} is already registered")
        DATASET_REGISTRY[name] = cls
        return cls

    return decorator


def build_dataset(name: str, **kwargs: Any) -> Dataset:
    if name not in DATASET_REGISTRY:
        raise KeyError(f"Unknown dataset {name!r}; registered: {sorted(DATASET_REGISTRY)}")
    return DATASET_REGISTRY[name](**kwargs)


@register_dataset("birdseg")
class BirdSegDataset(Dataset):
    """Returns a dict with the network input and, when masks exist, training/eval targets.

    keys: image (3,S,S float), size (H,W), key; with a mask and non-empty `min_values`:
    target (C,S,S float, mask transformed jointly with the image); if `keep_full_mask`:
    full_mask (H,W uint8) at the original resolution.
    """

    def __init__(
        self,
        samples: Sequence[Sample],
        transform: JointTransform,
        min_values: Sequence[int],
        keep_full_mask: bool = False,
        cache: Optional[Dict[Path, bytes]] = None,
    ) -> None:
        self.samples = list(samples)
        self.transform = transform
        self.min_values = [int(v) for v in min_values]
        self.keep_full_mask = keep_full_mask
        self.cache = cache or {}

    def __len__(self) -> int:
        return len(self.samples)

    def _source(self, path: Path) -> Source:
        return self.cache.get(path, path)

    def __getitem__(self, index: int) -> Dict[str, object]:
        sample = self.samples[index]
        image_np = read_image(self._source(sample.image_path))
        height, width = image_np.shape[:2]
        image = tv_tensors.Image(torch.from_numpy(image_np).permute(2, 0, 1))
        item: Dict[str, object] = {"key": sample.key, "size": (height, width)}
        needs_mask = sample.mask_path is not None and (self.keep_full_mask or self.min_values)
        if not needs_mask:
            item["image"] = _plain(self.transform(image))
            return item
        mask_np = read_mask(self._source(sample.mask_path))
        if mask_np.shape != (height, width):
            raise ValueError(f"{sample.key}: image {height}x{width} vs mask {mask_np.shape}")
        mask_full = torch.from_numpy(mask_np)
        if self.min_values:
            image_t, mask_t = self.transform(image, tv_tensors.Mask(mask_full[None]))
            item["target"] = make_targets(_plain(mask_t), self.min_values)
        else:
            image_t = self.transform(image)
        item["image"] = _plain(image_t)
        if self.keep_full_mask:
            item["full_mask"] = mask_full
        return item


def read_binary_mask(path: Path) -> np.ndarray:
    """Saved prediction (0/255 PNG) -> boolean mask."""
    return read_mask(path) > 127


def collate_samples(batch: List[Dict[str, object]]) -> Dict[str, object]:
    """Stack fixed-size tensors, keep variable-size ones (full masks, sizes, keys) as lists."""
    out: Dict[str, object] = {}
    for name in batch[0]:
        values = [item[name] for item in batch]
        if name in ("image", "target"):
            out[name] = torch.stack([torch.as_tensor(v) for v in values])
        else:
            out[name] = values
    return out


def sizes_of(batch: Dict[str, object]) -> List[Tuple[int, int]]:
    return [(int(h), int(w)) for h, w in batch["size"]]  # type: ignore[union-attr]


__all__ = [
    "DATASET_REGISTRY",
    "IMAGE_EXTENSIONS",
    "Sample",
    "BirdSegDataset",
    "build_dataset",
    "register_dataset",
    "read_binary_mask",
    "collate_samples",
    "find_images",
    "find_pairs",
    "list_files",
    "load_bytes",
    "make_targets",
    "read_image",
    "read_mask",
    "resolve_images_dir",
    "sizes_of",
]
