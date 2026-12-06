"""Untargeted pixel-space FGSM (Goodfellow et al., arXiv:1412.6572).

The model includes normalization. Only classification cross-entropy is attacked;
the auxiliary rotation objective is never used here.
"""

import math

import torch
from torch.nn import functional as F


EPSILONS = (0.0, 1 / 255, 2 / 255, 4 / 255, 8 / 255)


def classification_input_gradient(model, pixels, labels, mask=None):
    """Return d(sum CE)/d(raw pixels), without accumulating parameter gradients.

    Caller supplies eval-mode FP32 models. A mask excludes TPU padding from
    the objective. enable_grad also works inside an ordinary no_grad context.
    """
    if model.training:
        raise ValueError("FGSM requires model.eval()")
    if pixels.dtype != torch.float32:
        raise ValueError("FGSM requires float32 pixels")
    if torch.is_inference_mode_enabled():
        raise ValueError("FGSM cannot run inside inference_mode")
    with torch.enable_grad():
        inputs = pixels.detach().clone().requires_grad_(True)
        losses = F.cross_entropy(model(inputs), labels, reduction="none")
        loss = losses.sum() if mask is None else (losses * mask).sum()
        gradient, = torch.autograd.grad(loss, inputs)
    return gradient.detach()


def perturb(pixels, gradient, epsilon):
    if not math.isfinite(epsilon) or not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be finite and in [0, 1]")
    if pixels.shape != gradient.shape:
        raise ValueError("Gradient shape must match pixels")
    return (pixels.detach() + epsilon * gradient.sign()).clamp(0, 1).detach()
