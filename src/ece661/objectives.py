"""Loss extension point for B/C, plus the baseline/Cutout and rotation pilot."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch.nn import functional as F

from .models import CIFAR10_MEAN


@dataclass
class LossOutput:
    loss: torch.Tensor
    logits: torch.Tensor
    classification_loss: torch.Tensor
    auxiliary_loss: torch.Tensor


def cutout(images, length):
    """One square per image; raw-pixel fill equals the normalization mean.

    Centers can lie on the border; the square is clipped there (Cutout paper
    convention). Sampling and masking run on CPU before accelerator transfer.
    """
    if length == 0:
        return images
    n, _, h, w = images.shape
    cy = torch.randint(h, (n, 1, 1))
    cx = torch.randint(w, (n, 1, 1))
    yy = torch.arange(h).view(1, h, 1)
    xx = torch.arange(w).view(1, 1, w)
    inside = (yy >= cy - length // 2) & (yy < cy + (length + 1) // 2) & (xx >= cx - length // 2) & (xx < cx + (length + 1) // 2)
    fill = images.new_tensor(CIFAR10_MEAN).view(1, 3, 1, 1)
    return torch.where(inside.unsqueeze(1), fill, images)


def classification_objective(model, images, labels, config):
    logits = model(images)
    ce = F.cross_entropy(logits, labels)
    return LossOutput(ce, logits, ce, ce.new_zeros(()))


def mixup_objective(model, images, labels, config):
    """Mix inputs and both label losses with one batch-wide Beta sample.

    Cutout, when enabled, has already been applied by the shared trainer.
    Sample on CPU with checkpointed RNGs to avoid accelerator Beta/randperm
    requirements; transfer the scalar weight and fixed-shape permutation.
    """
    weight = torch.tensor(np.random.beta(config.mixup_alpha, config.mixup_alpha), dtype=images.dtype).to(images.device)
    permutation = torch.randperm(len(labels), device="cpu").to(images.device)
    mixed = weight * images + (1 - weight) * images[permutation]
    logits = model(mixed)
    ce = weight * F.cross_entropy(logits, labels) + (1 - weight) * F.cross_entropy(logits, labels[permutation])
    return LossOutput(ce, logits, ce, ce.new_zeros(()))


def rotation_objective(model, images, labels, config):
    """CE(unrotated) + weight * mean(CE(rotation k), k=0..3).

    Four extra forwards have the same batch shape as classification. They are
    included in timing. Every orientation contributes; no random-angle proxy.
    """
    logits = model(images)
    ce = F.cross_entropy(logits, labels)
    auxiliary = ce.new_zeros(())
    for k in range(4):
        targets = torch.full_like(labels, k)
        auxiliary = auxiliary + F.cross_entropy(model.rotation_logits(torch.rot90(images, k, (2, 3))), targets) / 4
    return LossOutput(ce + config.rotation_weight * auxiliary, logits, ce, auxiliary)


OBJECTIVES: dict[str, Callable] = {
    "baseline": classification_objective,
    "cutout": classification_objective,
    "mixup": mixup_objective,
    "cutout_mixup": mixup_objective,
    "rotation": rotation_objective,
    "cutout_rotation": rotation_objective,
}


def register_objective(name, objective):
    """Register before calling train.run(config); keep validation classification-only."""
    if name in OBJECTIVES:
        raise ValueError(f"Objective {name} already exists")
    OBJECTIVES[name] = objective
