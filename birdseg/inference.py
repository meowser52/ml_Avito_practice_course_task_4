"""Checkpoint loading, inference backends (plain / accelerated) and folder prediction.

Every backend shares the same preprocessing (eval transform on CPU) and postprocessing
(bilinear upsampling of logits to the original size, threshold); only the network
execution differs, which keeps speed and IoU comparisons fair.
"""

import argparse
import copy
import inspect
import logging
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from omegaconf import DictConfig
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .config import config_from_dict, target_index
from .data import build_dataset, collate_samples, find_images, resolve_images_dir, sizes_of
from .model import build_model
from .postprocess import flip_tta, logits_to_mask, save_mask_png
from .transforms import build_eval_transform

logger = logging.getLogger(__name__)

RUNNER_REGISTRY: Dict[str, Callable[..., "BaseRunner"]] = {}


def register_runner(name: str) -> Callable[[Callable[..., "BaseRunner"]], Callable[..., "BaseRunner"]]:
    def decorator(factory: Callable[..., "BaseRunner"]) -> Callable[..., "BaseRunner"]:
        RUNNER_REGISTRY[name] = factory
        return factory

    return decorator


def load_checkpoint(path: Path, device: torch.device) -> Tuple[nn.Module, DictConfig, Dict[str, Any]]:
    """Rebuild the model from the config stored in the checkpoint (no pretrained download)."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    cfg = config_from_dict(ckpt["config"], overrides=["model.pretrained=false"])
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval().to(device)
    logger.info("Loaded %s (epoch %s, %s)", path, ckpt.get("epoch"), cfg.model.encoder)
    return model, cfg, dict(ckpt.get("metrics", {}))


class BaseRunner:
    """Maps a normalised fp32 batch (B,3,S,S) on `self.device` to fp32 logits (B,C,S,S)."""

    device: torch.device

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class TorchRunner(BaseRunner):
    """PyTorch execution: optional fp16 weights/activations, channels_last and torch.compile.

    In reduced precision a batch whose logits are not finite (fp16 overflow) is recomputed with
    the original fp32 model, so an overflow can never silently turn into an empty mask.
    """

    def __init__(self, model: nn.Module, device: torch.device, dtype: torch.dtype = torch.float32,
                 channels_last: bool = False, compile_mode: Optional[str] = None, tta: bool = False) -> None:
        self.device, self.dtype, self.channels_last, self.tta = device, dtype, channels_last, tta
        net = copy.deepcopy(model).to(device=device, dtype=dtype).eval()
        if channels_last:
            net = net.to(memory_format=torch.channels_last)
        self.net: nn.Module = net if compile_mode is None else torch.compile(net, mode=compile_mode)
        self.reference: Optional[nn.Module] = None if dtype == torch.float32 else model.eval()

    def _forward(self, net: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return (flip_tta(net, x) if self.tta else net(x)).float()

    @torch.inference_mode()
    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        x = images.to(self.device, non_blocking=True)
        x_net = x.to(self.dtype)
        if self.channels_last:
            x_net = x_net.contiguous(memory_format=torch.channels_last)
        logits = self._forward(self.net, x_net)
        if self.reference is not None and not bool(torch.isfinite(logits).all()):
            logger.warning("Non-finite %s logits: recomputing the batch in fp32", self.dtype)
            logits = self._forward(self.reference.to(self.device), x.float())
        return logits


class OnnxRunner(BaseRunner):
    """ONNX Runtime on CPU (graph-level fusions, no Python overhead)."""

    def __init__(self, model: nn.Module, image_size: int, tta: bool = False) -> None:
        import onnxruntime as ort

        self.device, self.tta = torch.device("cpu"), tta
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = torch.get_num_threads()  # same thread budget as PyTorch
        with tempfile.TemporaryDirectory(prefix="birdseg_onnx_") as tmp:  # the session keeps the graph in RAM
            onnx_path = export_onnx(model, Path(tmp) / "model.onnx", image_size)
            self.session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])

    def _run(self, x: torch.Tensor) -> torch.Tensor:
        (out,) = self.session.run(["logits"], {"image": x.detach().cpu().numpy().astype(np.float32)})
        return torch.from_numpy(out)

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        logits = self._run(images)
        if self.tta:
            logits = (logits + torch.flip(self._run(torch.flip(images, dims=[3])), dims=[3])) / 2.0
        return logits


def export_onnx(model: nn.Module, path: Path, image_size: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    net = copy.deepcopy(model).float().cpu().eval()
    dummy = torch.randn(1, 3, image_size, image_size)
    kwargs: Dict[str, Any] = {"input_names": ["image"], "output_names": ["logits"], "opset_version": 17,
                              "dynamic_axes": {"image": {0: "batch"}, "logits": {0: "batch"}}}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False  # TorchScript-based exporter: no onnxscript dependency
    torch.onnx.export(net, (dummy,), str(path), **kwargs)
    logger.info("Exported ONNX model to %s (%.1f MB)", path, path.stat().st_size / 2**20)
    return path


@register_runner("fp32")
def _fp32(model: nn.Module, cfg: DictConfig, device: torch.device, tta: bool) -> BaseRunner:
    return TorchRunner(model, device, torch.float32, channels_last=False, tta=tta)


@register_runner("fp16")
def _fp16(model: nn.Module, cfg: DictConfig, device: torch.device, tta: bool) -> BaseRunner:
    if device.type == "cpu":
        raise ValueError("fp16 backend needs a GPU (cuda/mps); use 'onnx' on CPU")
    return TorchRunner(model, device, torch.float16, channels_last=True, tta=tta)


@register_runner("fp16_compile")
def _fp16_compile(model: nn.Module, cfg: DictConfig, device: torch.device, tta: bool) -> BaseRunner:
    """fp16 + channels_last + torch.compile (Inductor kernel fusion)."""
    if device.type != "cuda":
        raise ValueError("fp16_compile backend needs CUDA")
    return TorchRunner(model, device, torch.float16, channels_last=True, compile_mode="default", tta=tta)


@register_runner("fp16_cudagraphs")
def _fp16_cudagraphs(model: nn.Module, cfg: DictConfig, device: torch.device, tta: bool) -> BaseRunner:
    """As fp16_compile, plus CUDA graphs (mode='reduce-overhead') against kernel-launch overhead."""
    if device.type != "cuda":
        raise ValueError("fp16_cudagraphs backend needs CUDA")
    return TorchRunner(model, device, torch.float16, channels_last=True, compile_mode="reduce-overhead", tta=tta)


@register_runner("onnx")
def _onnx(model: nn.Module, cfg: DictConfig, device: torch.device, tta: bool) -> BaseRunner:
    if device.type != "cpu":
        raise ValueError("onnx backend runs on CPU only; pass --device cpu")
    return OnnxRunner(model, int(cfg.data.image_size), tta=tta)


def make_runner(backend: str, model: nn.Module, cfg: DictConfig, device: torch.device,
                tta: Optional[bool] = None) -> BaseRunner:
    if backend not in RUNNER_REGISTRY:
        raise KeyError(f"Unknown backend {backend!r}; available: {sorted(RUNNER_REGISTRY)}")
    use_tta = bool(cfg.infer.tta_hflip) if tta is None else tta
    return RUNNER_REGISTRY[backend](model, cfg, device, use_tta)


class Predictor:
    """Preprocessed batch -> binary masks (original size) of one target channel."""

    def __init__(self, runner: BaseRunner, cfg: DictConfig, target: Optional[str] = None,
                 threshold: Optional[float] = None) -> None:
        self.runner, self.cfg = runner, cfg
        self.channel = target_index(cfg, target)
        self.threshold = float(cfg.infer.threshold if threshold is None else threshold)

    @property
    def device(self) -> torch.device:
        return self.runner.device

    def logits(self, images: torch.Tensor) -> torch.Tensor:
        return self.runner(images)

    def masks_from_logits(self, logits: torch.Tensor, sizes: List[Tuple[int, int]]) -> List[torch.Tensor]:
        return [logits_to_mask(logits[i, self.channel], size, self.threshold) for i, size in enumerate(sizes)]

    def __call__(self, images: torch.Tensor, sizes: List[Tuple[int, int]]) -> List[torch.Tensor]:
        return self.masks_from_logits(self.logits(images), sizes)


def add_inference_args(parser: argparse.ArgumentParser) -> None:
    """CLI options shared by evaluate.py and predict.py."""
    parser.add_argument("--device", default="auto", help="auto | cuda | cuda:1 | mps | cpu")
    parser.add_argument("--backend", default="fp32", choices=sorted(RUNNER_REGISTRY),
                        help="fp32 = plain PyTorch (default); fp16 / fp16_compile / fp16_cudagraphs on GPU; "
                             "onnx on CPU")
    parser.add_argument("--target", default=None, help="output channel; default: main target of the checkpoint")
    parser.add_argument("--tta", choices=["config", "on", "off"], default="config", help="horizontal-flip TTA")
    parser.add_argument("--batch-size", type=int, default=None, help="default: infer.batch_size of the checkpoint")
    parser.add_argument("--num-workers", type=int, default=4)


def build_predictor(args: argparse.Namespace, model: nn.Module, cfg: DictConfig, device: torch.device) -> Predictor:
    tta = None if args.tta == "config" else args.tta == "on"
    predictor = Predictor(make_runner(args.backend, model, cfg, device, tta=tta), cfg, target=args.target)
    logger.info("Device %s, backend %s, target %s, TTA %s", device, args.backend,
                args.target or cfg.data.main_target, bool(cfg.infer.tta_hflip) if tta is None else tta)
    return predictor


def make_loader(dataset: Dataset, batch_size: int, num_workers: int,
                pin_memory: Optional[bool] = None) -> DataLoader:
    pin = torch.cuda.is_available() if pin_memory is None else pin_memory
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                      collate_fn=collate_samples, pin_memory=pin)


def predict_folder(predictor: Predictor, input_dir: Path, output_dir: Path, batch_size: int = 16,
                   num_workers: int = 4) -> int:
    """Write `<output_dir>/<relative path>.png` (0/255, original size) for every image under input_dir."""
    images_dir = resolve_images_dir(Path(input_dir))
    samples = find_images(images_dir)
    dataset = build_dataset(predictor.cfg.data.dataset, samples=samples,
                            transform=build_eval_transform(predictor.cfg), min_values=[])
    logger.info("Predicting %d images from %s -> %s", len(samples), images_dir, output_dir)
    written = 0
    for batch in make_loader(dataset, batch_size, num_workers):
        masks = predictor(batch["image"], sizes_of(batch))
        for key, mask in zip(batch["key"], masks, strict=True):
            save_mask_png(mask, output_dir, key)
            written += 1
    logger.info("Wrote %d masks to %s", written, output_dir)
    return written


__all__ = [
    "BaseRunner",
    "OnnxRunner",
    "Predictor",
    "RUNNER_REGISTRY",
    "TorchRunner",
    "add_inference_args",
    "build_predictor",
    "export_onnx",
    "load_checkpoint",
    "make_loader",
    "make_runner",
    "predict_folder",
]
