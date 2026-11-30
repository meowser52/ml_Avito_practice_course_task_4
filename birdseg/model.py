"""U-Net: ImageNet-pretrained timm encoder + decoder written from scratch.

The encoder returns feature maps at strides (2,) 4, 8, 16, 32. The decoder starts from the
deepest map and, five times, upsamples x2, concatenates the encoder map of the same stride
(skip connection) and applies two Conv-BN-ReLU layers. Strides without an encoder map
(e.g. 2 and 1 for ConvNeXt) get no skip, or the optional full-resolution "input skip".
A 3x3 conv head outputs one logit map per target (binarisation of the soft mask).
"""

import logging
import math
from typing import Callable, Dict, List, Optional, Sequence, Type

import timm
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import nn

logger = logging.getLogger(__name__)

MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {}

NO_SKIP = -2
INPUT_SKIP = -1


def register_model(name: str) -> Callable[[Type[nn.Module]], Type[nn.Module]]:
    def decorator(cls: Type[nn.Module]) -> Type[nn.Module]:
        if name in MODEL_REGISTRY:
            raise KeyError(f"Model {name!r} is already registered")
        MODEL_REGISTRY[name] = cls
        return cls

    return decorator


def build_model(cfg: DictConfig) -> nn.Module:
    name = cfg.model.name
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model {name!r}; registered: {sorted(MODEL_REGISTRY)}")
    model = MODEL_REGISTRY[name](cfg)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("Built %s (%s), %.1fM parameters", name, cfg.model.encoder, n_params / 1e6)
    return model


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class SCSE(nn.Module):
    """Concurrent spatial and channel squeeze & excitation (Roy et al., 2018)."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(nn.Conv2d(channels, 1, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.channel_gate(x) + x * self.spatial_gate(x)


class DecoderBlock(nn.Module):
    """x2 upsample -> concat skip (if any) -> 2x Conv-BN-ReLU (-> optional scSE)."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, attention: bool) -> None:
        super().__init__()
        self.conv1 = ConvBNReLU(in_channels + skip_channels, out_channels)
        self.conv2 = ConvBNReLU(out_channels, out_channels)
        self.attention: nn.Module = SCSE(out_channels) if attention else nn.Identity()

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        else:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.attention(self.conv2(self.conv1(x)))


class TimmEncoder(nn.Module):
    """Multi-scale feature extractor from timm (`features_only=True`)."""

    def __init__(self, name: str, pretrained: bool, drop_path_rate: float = 0.0) -> None:
        super().__init__()
        kwargs = {"drop_path_rate": drop_path_rate} if drop_path_rate > 0 else {}
        self.body = timm.create_model(name, pretrained=pretrained, features_only=True, **kwargs)
        self.channels: List[int] = list(self.body.feature_info.channels())
        self.reductions: List[int] = list(self.body.feature_info.reduction())

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return list(self.body(x))


def _skip_plan(reductions: Sequence[int], input_skip: bool) -> List[int]:
    """For each decoder block: index of the encoder map to concatenate, INPUT_SKIP or NO_SKIP."""
    deepest = reductions[-1]
    n_blocks = int(round(math.log2(deepest)))
    if 2**n_blocks != deepest:
        raise ValueError(f"Deepest encoder stride must be a power of two, got {deepest}")
    plan = []
    for i in range(n_blocks):
        stride = deepest // 2 ** (i + 1)
        if stride in reductions[:-1]:
            plan.append(list(reductions).index(stride))
        elif stride == 1 and input_skip:
            plan.append(INPUT_SKIP)
        else:
            plan.append(NO_SKIP)
    return plan


@register_model("unet")
class UNet(nn.Module):
    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        mcfg = cfg.model
        self.encoder = TimmEncoder(mcfg.encoder, pretrained=mcfg.pretrained, drop_path_rate=mcfg.drop_path_rate)
        self.skip_plan = _skip_plan(self.encoder.reductions, mcfg.input_skip)
        decoder_channels = list(mcfg.decoder_channels)
        if len(decoder_channels) != len(self.skip_plan):
            raise ValueError(f"Need {len(self.skip_plan)} decoder_channels, got {decoder_channels}")
        self.input_stem: Optional[nn.Module] = None
        if INPUT_SKIP in self.skip_plan:
            ch = int(mcfg.input_skip_channels)
            self.input_stem = nn.Sequential(ConvBNReLU(3, ch), ConvBNReLU(ch, ch))
        blocks = []
        in_channels = self.encoder.channels[-1]
        for source, out_channels in zip(self.skip_plan, decoder_channels, strict=True):
            if source >= 0:
                skip_channels = self.encoder.channels[source]
            elif source == INPUT_SKIP:
                skip_channels = int(mcfg.input_skip_channels)
            else:
                skip_channels = 0
            blocks.append(DecoderBlock(in_channels, skip_channels, out_channels, bool(mcfg.attention)))
            in_channels = out_channels
        self.decoder = nn.ModuleList(blocks)
        self.head = nn.Conv2d(in_channels, len(cfg.data.targets), kernel_size=3, padding=1)
        self._init_decoder(float(mcfg.head_bias_init))
        logger.debug("Encoder channels %s, reductions %s, skip plan %s",
                     self.encoder.channels, self.encoder.reductions, self.skip_plan)

    def _init_decoder(self, head_bias: float) -> None:
        modules = list(self.decoder.modules()) + ([] if self.input_stem is None else list(self.input_stem.modules()))
        for module in modules:
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.constant_(self.head.bias, head_bias)  # prior share of bird pixels: sigmoid(head_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        stem = self.input_stem(x) if self.input_stem is not None else None
        y = features[-1]
        for block, source in zip(self.decoder, self.skip_plan, strict=True):
            if source >= 0:
                skip = features[source]
            elif source == INPUT_SKIP:
                skip = stem
            else:
                skip = None
            y = block(y, skip)
        return self.head(y)

    def param_groups(self) -> Dict[str, List[nn.Parameter]]:
        """Encoder vs randomly initialised parts (decoder, stem, head) for separate LRs."""
        encoder = list(self.encoder.parameters())
        encoder_ids = {id(p) for p in encoder}
        rest = [p for p in self.parameters() if id(p) not in encoder_ids]
        return {"encoder": encoder, "decoder": rest}


__all__ = ["MODEL_REGISTRY", "register_model", "build_model", "UNet", "DecoderBlock", "TimmEncoder"]
