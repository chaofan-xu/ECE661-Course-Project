"""Compare CPU/device logits and pixel gradients, then time real SGD steps."""

import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .attacks import classification_input_gradient, perturb
from .config import TrainConfig
from .models import ResNet20
from .objectives import classification_objective, rotation_objective
from .runtime import Runtime, environment_info
from .train import DEFAULT_TPU_MOUNT, require_tpu_mount, utc_now, write_json


def compare(backend, batch_size=8, steps=3, seed=42):
    if batch_size < 2 or steps < 2:
        raise ValueError("Use batch_size >= 2 and steps >= 2 to include a warm step")
    torch.set_num_threads(4)
    runtime = Runtime(backend, seed)
    generator = torch.Generator().manual_seed(seed + 1)
    images = torch.rand((batch_size, 3, 32, 32), generator=generator)
    labels = torch.arange(batch_size) % 10
    report = {
        "time_utc": utc_now(), "backend": backend, "device": str(runtime.device),
        "environment": environment_info(), "synthetic": True, "official_test_used": False,
        "precision": "float32", "xla_mat_mul_precision": runtime.xla_mat_mul_precision,
        "batch_size": batch_size,
        "tolerances": {"logit_atol": 2e-4, "logit_rtol": 2e-3, "gradient_relative_l2": 0.02},
        "cases": {}, "passed": True,
    }
    for method in ("baseline", "rotation"):
        config = TrainConfig(method=method, rotation_weight=0.1 if method == "rotation" else 0)
        objective = rotation_objective if method == "rotation" else classification_objective
        cpu_model = ResNet20(rotation_head=method == "rotation").eval()
        model = ResNet20(rotation_head=method == "rotation")
        model.load_state_dict(cpu_model.state_dict())
        model = model.to(runtime.device).eval()
        cpu_images = images.clone().requires_grad_(True)
        reference = objective(cpu_model, cpu_images, labels, config)
        reference.loss.backward()
        device_images = images.to(runtime.device).detach().requires_grad_(True)
        result = objective(model, device_images, labels.to(runtime.device), config)
        result.loss.backward()
        runtime.sync()
        output = result.logits.detach().cpu()
        gradient = device_images.grad.detach().cpu()
        reference_gradient = cpu_images.grad.detach()
        relative_l2 = float((gradient - reference_gradient).norm() / reference_gradient.norm().clamp_min(1e-12))
        logits_close = torch.allclose(output, reference.logits.detach(), atol=2e-4, rtol=2e-3)
        loss_close = torch.allclose(result.loss.detach().cpu(), reference.loss.detach(), atol=2e-4, rtol=2e-3)
        passed = bool(logits_close and loss_close and relative_l2 <= 0.02 and torch.isfinite(gradient).all() and gradient.norm() > 0)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        model.train()
        step_seconds, losses = [], []
        for _ in range(steps):
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            trained = objective(model, images.to(runtime.device), labels.to(runtime.device), config)
            trained.loss.backward()
            runtime.step(optimizer)
            step_seconds.append(time.perf_counter() - started)
            losses.append(float(trained.loss.detach().cpu()))
        finite_losses = all(torch.isfinite(torch.tensor(losses)))
        case = {
            "passed": passed and finite_losses,
            "logits_close": logits_close, "loss_close": loss_close,
            "max_logit_abs_error": float((output - reference.logits.detach()).abs().max()),
            "gradient_relative_l2_error": relative_l2,
            "gradient_norm": float(gradient.norm()),
            "step_seconds": step_seconds, "training_losses": losses,
            "first_step_includes_compile": backend != "cpu",
            "warm_mean_step_seconds": sum(step_seconds[1:]) / (steps - 1),
        }
        report["cases"][method] = case
        report["passed"] = report["passed"] and case["passed"]
        # FGSM attacks classification CE even when a rotation head exists.
        # Use identical, non-default running statistics to exercise eval BN.
        model.eval()
        cpu_model.load_state_dict({key: value.detach().cpu() for key, value in model.state_dict().items()})
        cpu_model.eval()
        reference_attack_gradient = classification_input_gradient(cpu_model, images, labels)
        attack_gradient = classification_input_gradient(model, images.to(runtime.device), labels.to(runtime.device))
        adversarial = perturb(images.to(runtime.device), attack_gradient, 8 / 255)
        runtime.sync()
        actual = attack_gradient.cpu()
        relative = float((actual - reference_attack_gradient).norm() / reference_attack_gradient.norm().clamp_min(1e-12))
        adversarial_cpu = adversarial.cpu()
        bound = float((adversarial_cpu - images).abs().max())
        attack_passed = bool(torch.isfinite(actual).all() and actual.norm() > 0
                             and relative <= 0.02 and bound <= 8 / 255 + 1e-6
                             and adversarial_cpu.min() >= 0 and adversarial_cpu.max() <= 1)
        case["fgsm_classification_gradient"] = {
            "passed": attack_passed, "gradient_relative_l2_error": relative,
            "max_observed_linf": bound, "epsilon": 8 / 255,
        }
        report["passed"] = report["passed"] and attack_passed
    # Explicit RNG round trip: required for epoch-boundary checkpoint resume.
    state = runtime.rng_state()
    before = torch.rand((8,), device=runtime.device).cpu()
    runtime.restore_rng(state)
    after = torch.rand((8,), device=runtime.device).cpu()
    report["rng_roundtrip_passed"] = torch.equal(before, after)
    report["passed"] = report["passed"] and report["rng_roundtrip_passed"]
    report["scope"] = "Operator/gradient/timing smoke check only; CIFAR convergence and platform cost require a real-data pilot."
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cpu", "torchtpu", "xla"], default="cpu")
    parser.add_argument("--output", required=True)
    parser.add_argument("--tpu-mount", default=DEFAULT_TPU_MOUNT,
                        help="Mounted persistent storage for TPU output (default: %(default)s)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    output = Path(args.output)
    if args.backend != "cpu":
        try:
            require_tpu_mount(args.tpu_mount, output=output)
        except (RuntimeError, ValueError) as exc:
            parser.error(str(exc))
    if output.exists():
        parser.error("Output already exists; choose a new pilot output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = compare(args.backend, args.batch_size, args.steps)
    write_json(output, report)
    print(f"Pilot passed={report['passed']}; report={output}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
