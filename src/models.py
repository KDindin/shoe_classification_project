"""Model definitions: scratch CNN (Model A) and ResNet-18 (Model B).

Architectural choices are fixed per model family and recorded in the configs
(configs/scratch_cnn.yaml, configs/resnet18.yaml).  The same architecture is
used for every seed.
"""
from __future__ import annotations

import torch
import torch.nn as nn

NUM_CLASSES = 7


# ---------------------------------------------------------------------------
# Model A — compact CNN trained from scratch (plan 7.1)
#   Block k: Conv3x3(in->out) + BatchNorm2d + ReLU + MaxPool2x2
#   Channels: 32 -> 64 -> 128 -> 256
#   Global average pooling -> Dropout -> Linear(256 -> 7 logits)
# All weights random (default PyTorch initialisation).
# For a 224x224 input the spatial size is 224 -> 112 -> 56 -> 28 -> 14 after
# the four poolings; GAP collapses 14x14 to a 256-vector.
# ---------------------------------------------------------------------------
class ScratchCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        channels=(32, 64, 128, 256),
        conv_kernel: int = 3,
        padding: int = 1,
        batchnorm: bool = True,
        dropout: float = 0.4,
        activation: str = "relu",
    ):
        super().__init__()
        act_cls = {"relu": nn.ReLU, "gelu": nn.GELU, "leaky_relu": nn.LeakyReLU}[activation.lower()]
        blocks = []
        in_ch = 3
        for out_ch in channels:
            layers = [nn.Conv2d(in_ch, int(out_ch), kernel_size=conv_kernel, padding=padding, bias=not batchnorm)]
            if batchnorm:
                layers.append(nn.BatchNorm2d(int(out_ch)))
            layers.append(act_cls(inplace=True))
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            blocks.append(nn.Sequential(*layers))
            in_ch = int(out_ch)
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=float(dropout))
        self.classifier = nn.Linear(in_ch, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.classifier(x)


def build_scratch_cnn(cfg: dict | None = None) -> ScratchCNN:
    cfg = cfg or {}
    return ScratchCNN(
        num_classes=int(cfg.get("num_classes", NUM_CLASSES)),
        channels=tuple(cfg.get("channels", [32, 64, 128, 256])),
        conv_kernel=int(cfg.get("conv_kernel", 3)),
        padding=int(cfg.get("padding", 1)),
        batchnorm=bool(cfg.get("batchnorm", True)),
        dropout=float(cfg.get("dropout", 0.4)),
        activation=str(cfg.get("activation", "relu")),
    )


# ---------------------------------------------------------------------------
# Model B — ResNet-18 with ImageNet pretrained weights (plan 7.2)
#   torchvision.models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
#   final fc replaced by Linear(512 -> 7)
# ---------------------------------------------------------------------------
def build_resnet18(cfg: dict | None = None):
    from torchvision import models

    cfg = cfg or {}
    num_classes = int(cfg.get("num_classes", NUM_CLASSES))
    pretrained = bool(cfg.get("pretrained", True))
    weights_name = str(cfg.get("weights", "IMAGENET1K_V1"))

    weights = None
    if pretrained:
        weights = getattr(models.ResNet18_Weights, weights_name)
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def set_backbone_trainable_resnet18(model, trainable: bool) -> None:
    """Freeze/unfreeze every layer except the final fc head."""
    for name, p in model.named_parameters():
        if name.startswith("fc."):
            p.requires_grad = True
        else:
            p.requires_grad = bool(trainable)


def build_model(model_name: str, cfg: dict | None = None):
    name = model_name.lower()
    if name in ("scratch_cnn", "scratch", "cnn"):
        return build_scratch_cnn(cfg)
    if name in ("resnet18", "resnet_18"):
        return build_resnet18(cfg)
    raise ValueError(f"unknown model {model_name!r}")


def count_parameters(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}
