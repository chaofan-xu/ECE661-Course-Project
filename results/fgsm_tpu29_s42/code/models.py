"""CIFAR ResNet-20 written for this project, following He et al. (2016).

The network uses parameter-free option-A shortcuts and receives raw [0, 1]
pixels. Normalization belongs to the model so future pixel-space FGSM attacks
differentiate through the same preprocessing used during training.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


# Fixed dataset statistics, shared by every configuration (no test-set fit).
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


class _BatchNorm2d(nn.BatchNorm2d):
    """Keep eval-mode gradients available on the PyTorch/XLA backend."""

    def forward(self, x: Tensor) -> Tensor:
        if (x.device.type == "xla" and not self.training and torch.is_grad_enabled()
                and self.running_mean is not None and self.running_var is not None):
            return self._eval_with_running_stats(x)
        return super().forward(x)

    def _eval_with_running_stats(self, x: Tensor) -> Tensor:
        # PyTorch/XLA 2.9 forwards empty saved statistics to eval-mode BN backward.
        self._check_input_dim(x)
        shape = (1, -1, 1, 1)
        inv_std = (self.running_var + self.eps).rsqrt()
        out = (x - self.running_mean.view(shape)) * inv_std.view(shape)
        if self.weight is not None:
            out = out * self.weight.view(shape)
        if self.bias is not None:
            out = out + self.bias.view(shape)
        return out


class BasicBlock(nn.Module):
    """Two 3x3 convolutions, with the original CIFAR option-A shortcut."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = _BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = _BatchNorm2d(out_channels)
        self.stride = stride
        self.channel_pad = out_channels - in_channels

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        if self.stride != 1 or self.channel_pad:
            residual = x[:, :, :: self.stride, :: self.stride]
            # Tensor padding is ordered from the final dimension backwards.
            left = self.channel_pad // 2
            residual = F.pad(residual, (0, 0, 0, 0, left, self.channel_pad - left))
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class ResNet20(nn.Module):
    """6n+2-layer CIFAR classifier (n=3), optionally with a rotation head.

    ``forward`` always returns only the ten classification logits. Auxiliary
    rotation training calls ``rotation_logits`` separately on rotated pixels.
    All learnable parameters start in float32; precision is controlled by the
    common runtime, never individually by a method.
    """

    def __init__(self, rotation_head: bool = False):
        super().__init__()
        self.register_buffer("mean", torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CIFAR10_STD).view(1, 3, 1, 1))
        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn1 = _BatchNorm2d(16)
        self.stage1 = self._stage(16, 16, stride=1)
        self.stage2 = self._stage(16, 32, stride=2)
        self.stage3 = self._stage(32, 64, stride=2)
        self.classifier = nn.Linear(64, 10)
        self.rotation_head = nn.Linear(64, 4) if rotation_head else None
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    @staticmethod
    def _stage(in_channels: int, out_channels: int, stride: int) -> nn.Sequential:
        return nn.Sequential(
            BasicBlock(in_channels, out_channels, stride),
            BasicBlock(out_channels, out_channels),
            BasicBlock(out_channels, out_channels),
        )

    def forward_features(self, pixels: Tensor) -> Tensor:
        x = (pixels - self.mean) / self.std
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.stage3(self.stage2(self.stage1(x)))
        return x.mean(dim=(2, 3))

    def forward(self, pixels: Tensor) -> Tensor:
        return self.classifier(self.forward_features(pixels))

    def rotation_logits(self, pixels: Tensor) -> Tensor:
        if self.rotation_head is None:
            raise RuntimeError("Construct ResNet20(rotation_head=True) for the auxiliary objective.")
        return self.rotation_head(self.forward_features(pixels))
