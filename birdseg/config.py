"""Experiment configuration: typed, immutable schema + YAML files with `_base_` inheritance."""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MAX_BASE_DEPTH = 8


@dataclass(frozen=True)
class TargetSpec:
    """One binarisation of the soft CUB mask: pixel is positive if value >= min_value."""

    name: str = "majority"
    min_value: int = 128


def _default_targets() -> List[TargetSpec]:
    return [
        TargetSpec(name="any", min_value=1),
        TargetSpec(name="majority", min_value=128),
        TargetSpec(name="all", min_value=255),
    ]


@dataclass(frozen=True)
class DataConfig:
    dataset: str = "birdseg"
    image_size: int = 384
    num_workers: int = 8
    cache_in_memory: bool = False
    mean: List[float] = field(default_factory=lambda: list(IMAGENET_MEAN))
    std: List[float] = field(default_factory=lambda: list(IMAGENET_STD))
    targets: List[TargetSpec] = field(default_factory=_default_targets)
    main_target: str = "majority"


@dataclass(frozen=True)
class AugConfig:
    random_resized_crop: bool = True
    rrc_scale: List[float] = field(default_factory=lambda: [0.5, 1.0])
    rrc_ratio: List[float] = field(default_factory=lambda: [0.75, 1.333])
    hflip_p: float = 0.5
    affine_p: float = 0.5
    degrees: float = 15.0
    translate: float = 0.05
    scale: List[float] = field(default_factory=lambda: [0.9, 1.1])
    color_jitter_p: float = 0.8
    brightness: float = 0.3
    contrast: float = 0.3
    saturation: float = 0.3
    hue: float = 0.05
    grayscale_p: float = 0.05
    blur_p: float = 0.1
    blur_kernel: int = 5
    blur_sigma: List[float] = field(default_factory=lambda: [0.1, 1.5])


@dataclass(frozen=True)
class ModelConfig:
    name: str = "unet"
    encoder: str = "resnet34.tv_in1k"
    pretrained: bool = True
    decoder_channels: List[int] = field(default_factory=lambda: [256, 128, 64, 32, 16])
    attention: bool = False
    input_skip: bool = False
    input_skip_channels: int = 16
    drop_path_rate: float = 0.0
    head_bias_init: float = -2.0


@dataclass(frozen=True)
class LossConfig:
    bce_weight: float = 1.0
    dice_weight: float = 1.0
    lovasz_weight: float = 0.0
    target_weights: Optional[List[float]] = None


@dataclass(frozen=True)
class OptimConfig:
    lr: float = 3e-4
    encoder_lr_mult: float = 0.3
    weight_decay: float = 1e-4
    warmup_epochs: float = 1.0
    warmup_start_factor: float = 0.01
    min_lr_ratio: float = 0.01


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 30
    batch_size: int = 16
    amp: str = "auto"
    grad_clip: float = 1.0
    ema_decay: float = 0.0
    channels_last: bool = True
    log_every: int = 50
    image_log_every: int = 5
    deterministic: bool = False


@dataclass(frozen=True)
class InferConfig:
    batch_size: int = 16
    threshold: float = 0.5
    tta_hflip: bool = False


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "unet"
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    aug: AugConfig = field(default_factory=AugConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    infer: InferConfig = field(default_factory=InferConfig)


def _load_yaml_with_base(path: Path, depth: int = 0) -> DictConfig:
    """Load a YAML file; a `_base_` key names a parent file (relative path) to merge under it."""
    if depth > MAX_BASE_DEPTH:
        raise ValueError(f"Too deep `_base_` chain at {path}")
    cfg = OmegaConf.load(path)
    if not isinstance(cfg, DictConfig):
        raise ValueError(f"Config {path} must be a mapping")
    base_name = cfg.pop("_base_", None)
    if base_name is None:
        return cfg
    base_cfg = _load_yaml_with_base((path.parent / str(base_name)).resolve(), depth + 1)
    return OmegaConf.merge(base_cfg, cfg)


def _validate_and_freeze(cfg: DictConfig) -> DictConfig:
    names = [t.name for t in cfg.data.targets]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate target names: {names}")
    if cfg.data.main_target not in names:
        raise ValueError(f"main_target={cfg.data.main_target!r} is not one of {names}")
    OmegaConf.set_readonly(cfg, True)
    return cfg


def load_config(path: Path, overrides: Optional[Sequence[str]] = None) -> DictConfig:
    """Schema defaults <- YAML file (with bases) <- CLI dot-list overrides (`train.epochs=5`)."""
    schema = OmegaConf.structured(ExperimentConfig)
    file_cfg = _load_yaml_with_base(Path(path).resolve())
    cli_cfg = OmegaConf.from_dotlist(list(overrides or []))
    cfg = OmegaConf.merge(schema, file_cfg, cli_cfg)
    logger.debug("Resolved config:\n%s", OmegaConf.to_yaml(cfg))
    return _validate_and_freeze(cfg)


def config_from_dict(data: Dict[str, Any], overrides: Optional[Sequence[str]] = None) -> DictConfig:
    """Rebuild a config stored inside a checkpoint (plain dict); keys added later get defaults."""
    schema = OmegaConf.structured(ExperimentConfig)
    cfg = OmegaConf.merge(schema, OmegaConf.create(data), OmegaConf.from_dotlist(list(overrides or [])))
    return _validate_and_freeze(cfg)


def config_to_dict(cfg: DictConfig) -> Dict[str, Any]:
    container = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(container, dict)
    return container


def target_names(cfg: DictConfig) -> List[str]:
    return [str(t.name) for t in cfg.data.targets]


def target_min_values(cfg: DictConfig) -> Dict[str, int]:
    """GT binarisation rules: target name -> minimal mask value of a bird pixel (channel order)."""
    return {str(t.name): int(t.min_value) for t in cfg.data.targets}


def target_index(cfg: DictConfig, name: Optional[str] = None) -> int:
    """Output channel of the given target (defaults to `data.main_target`)."""
    names = target_names(cfg)
    key = cfg.data.main_target if name is None else name
    if key not in names:
        raise ValueError(f"Unknown target {key!r}; available: {names}")
    return names.index(key)


__all__ = [
    "ExperimentConfig",
    "TargetSpec",
    "load_config",
    "config_from_dict",
    "config_to_dict",
    "target_names",
    "target_min_values",
    "target_index",
]
