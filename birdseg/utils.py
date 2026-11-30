"""Seeding, logging, device/precision selection, EMA of weights, small IO helpers."""

import copy
import json
import logging
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import timm
import torch
import torchvision
from torch import nn

logger = logging.getLogger(__name__)


def setup_logging(log_file: Optional[Path] = None, level: int = logging.INFO) -> None:
    handlers: list = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    """DataLoader worker_init_fn: derive numpy/random seeds from the torch worker seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_amp_dtype(mode: str, device: torch.device) -> Optional[torch.dtype]:
    """'auto' -> bf16 on Ampere+ GPUs, fp16 on older CUDA GPUs (T4, 2080 Ti), off on CPU/MPS.

    `torch.cuda.is_bf16_supported()` is also True on Turing, where bf16 is only emulated and
    very slow, so the compute capability is checked instead.
    """
    if mode == "off" or device.type != "cuda":
        return None
    if mode == "bf16":
        return torch.bfloat16
    if mode == "fp16":
        return torch.float16
    if mode == "auto":
        major, _ = torch.cuda.get_device_capability(device)
        return torch.bfloat16 if major >= 8 else torch.float16
    raise ValueError(f"Unknown amp mode {mode!r} (auto|bf16|fp16|off)")


class ModelEma:
    """Exponential moving average of model weights with a constant decay; BN running stats are
    averaged too. With decay 0.999 the average needs a few epochs to forget the random initial
    decoder weights, so the EMA model is weak in the first epochs (visible in exp4's curves).
    """

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for param in self.module.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        ema_state = self.module.state_dict()
        for name, value in model.state_dict().items():
            target = ema_state[name]
            if value.dtype.is_floating_point:
                target.mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)
            else:
                target.copy_(value)


def save_json(data: Dict[str, Any], path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def environment_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "timm": timm.__version__,
        "platform": platform.platform(),
    }
    if torch.cuda.is_available():
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


__all__ = [
    "ModelEma",
    "environment_info",
    "resolve_amp_dtype",
    "resolve_device",
    "save_json",
    "seed_everything",
    "seed_worker",
    "setup_logging",
]
