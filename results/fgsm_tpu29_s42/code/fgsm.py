"""Evaluate selected models with their own white-box, untargeted FGSM gradients."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .attacks import EPSILONS, classification_input_gradient, perturb
from .evaluation import evaluation_dataset, selected_checkpoint
from .models import ResNet20
from .runtime import Runtime, environment_info
from .train import DEFAULT_TPU_MOUNT, require_tpu_mount, utc_now, write_json


def evaluate_fgsm(model, loader, runtime, batch_size, epsilons=EPSILONS):
    """Count all real samples, including initially misclassified images.

    Compute one classification gradient per image and reuse it across epsilons.
    Evaluation-mode BatchNorm makes padded examples independent of real ones.
    """
    if not epsilons or epsilons[0] != 0 or len(set(epsilons)) != len(epsilons):
        raise ValueError("Unique epsilons must start with zero")
    for epsilon in epsilons:
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in [0,1]")
    model.eval()
    started = time.perf_counter()
    totals = torch.zeros((len(epsilons), 4), device=runtime.device)
    observed_linf = [0.0] * len(epsilons)
    zero_gradient_samples = 0
    for images, labels in loader:
        count = len(labels)
        if not 0 < count <= batch_size:
            raise ValueError("Loader batch size exceeds the fixed evaluation batch")
        if images.dtype != torch.float32 or not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
            raise ValueError("Expected finite float32 raw pixels in [0,1]")
        if count < batch_size:
            images = torch.cat([images, images.new_zeros((batch_size - count, *images.shape[1:]))])
            labels = torch.cat([labels, labels.new_zeros(batch_size - count)])
        images, labels = images.to(runtime.device), labels.to(runtime.device)
        mask = (torch.arange(batch_size) < count).to(runtime.device)
        gradient = classification_input_gradient(model, images, labels, mask)
        runtime.sync()
        cpu_gradient = gradient[:count].cpu()
        if not torch.isfinite(cpu_gradient).all():
            raise RuntimeError("Nonfinite FGSM input gradient")
        zero_gradient_samples += int((cpu_gradient.flatten(1).abs().sum(1) == 0).sum())
        clean_correct = None
        for index, epsilon in enumerate(epsilons):
            adversarial = perturb(images, gradient, epsilon)
            with torch.no_grad():
                logits = model(adversarial)
                loss = F.cross_entropy(logits, labels, reduction="none")
                correct = logits.argmax(1) == labels
                if index == 0:
                    clean_correct = correct
                broken = clean_correct & ~correct & mask
                totals[index] += torch.stack([(loss * mask).sum(), (correct & mask).sum(),
                                               mask.sum(), broken.sum()])
                delta = (adversarial[:count] - images[:count]).abs().max()
            runtime.sync()
            observed_linf[index] = max(observed_linf[index], float(delta.cpu()))
            if observed_linf[index] > epsilon + 1e-6:
                raise RuntimeError("FGSM perturbation exceeds its pixel-space bound")
    runtime.sync()
    values = totals.cpu().tolist()
    if values[0][2] == 0:
        raise ValueError("Evaluation dataset is empty")
    if zero_gradient_samples == int(values[0][2]) and any(e > 0 for e in epsilons):
        raise RuntimeError("All input gradients are zero; inspect model and backend")
    clean_count = int(values[0][1])
    conditions = []
    for epsilon, (loss, correct, count, broken), linf in zip(epsilons, values, observed_linf):
        conditions.append({"epsilon": epsilon, "epsilon_255": round(epsilon * 255, 8),
                           "accuracy": correct / count, "correct": int(correct), "samples": int(count),
                           "loss": loss / count, "max_observed_linf": linf,
                           "clean_correct": clean_count, "clean_correct_fooled": int(broken),
                           "attack_success_on_clean_correct": broken / clean_count if clean_count else None})
    return {"conditions": conditions, "zero_gradient_samples": zero_gradient_samples,
            "seconds": time.perf_counter() - started}


def write_csv(path, report):
    fields = ("method", "run_name", "split", "pilot", "epsilon", "epsilon_255", "accuracy",
              "correct", "samples", "loss", "max_observed_linf", "clean_correct",
              "clean_correct_fooled", "attack_success_on_clean_correct")
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for method, model in report["models"].items():
            if "conditions" not in model:
                continue
            for row in model["conditions"]:
                writer.writerow({"method": method, "run_name": model["training_config"]["name"],
                                 "split": report["protocol"]["dataset"],
                                 "pilot": report["protocol"]["pilot"], **row})
    temporary.replace(path)


def run(args):
    if args.batch_size < 1 or args.cpu_threads < 1 or (args.max_samples is not None and args.max_samples < 1):
        raise ValueError("Batch size, thread count and max samples must be positive")
    if args.split == "test" and (args.allow_pilot or args.max_samples is not None):
        raise ValueError("Official-test evaluation requires completed formal runs and all 10000 images")
    if args.backend != "cpu":
        require_tpu_mount(args.tpu_mount, output=args.output_dir, data=args.data_root, split=args.split_path)
    torch.set_num_threads(args.cpu_threads)
    split_hash = sha256(args.split_path.read_bytes()).hexdigest()
    # Validate model selection evidence BEFORE opening any official-test images.
    checkpoints = [selected_checkpoint(path, split_hash, args.allow_pilot) for path in args.checkpoint]
    methods = [record["training_config"]["method"] for _, record in checkpoints]
    if len(set(methods)) != len(methods):
        raise ValueError("Supply one selected checkpoint per method")
    dataset, data_info = evaluation_dataset(args.data_root, args.split_path, args.split)
    if args.max_samples is not None:
        dataset = Subset(dataset, range(min(len(dataset), args.max_samples)))
    runtime = Runtime(args.backend, data_info["split_seed"])
    source_paths = [Path(__file__), Path(__file__).with_name("attacks.py"),
                    Path(__file__).with_name("evaluation.py"), Path(__file__).with_name("models.py"),
                    Path(__file__).with_name("runtime.py"), Path(__file__).with_name("data.py")]
    protocol = {**data_info, "samples": len(dataset), "batch_size": args.batch_size,
                "epsilons": list(EPSILONS), "attack": "untargeted_white_box_fgsm",
                "loss": "classification_cross_entropy_true_labels", "pixel_space": "[0,1]",
                "precision": "float32", "backend": args.backend,
                "xla_mat_mul_precision": runtime.xla_mat_mul_precision,
                "environment": environment_info(), "max_samples": args.max_samples,
                "pilot": args.allow_pilot or args.max_samples is not None,
                "source_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in source_paths}}
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".running.lock"
    with lock.open("x"):
        pass
    try:
        report_path = output / "report.json"
        if report_path.exists():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if report.get("schema_version") != 1 or report["protocol"] != protocol:
                raise ValueError("Evaluation settings changed; use a new output directory")
        else:
            report = {"schema_version": 1, "created_utc": utc_now(), "protocol": protocol, "models": {}}
        for _, record in checkpoints:
            method = record["training_config"]["method"]
            previous = report["models"].get(method)
            if previous and previous["checkpoint_sha256"] != record["checkpoint_sha256"]:
                raise ValueError(f"Different selected checkpoint for {method}; use a new output directory")
        (output / "code").mkdir(exist_ok=True)
        for path in source_paths:
            (output / "code" / path.name).write_bytes(path.read_bytes())
        (output / "split.npz").write_bytes(args.split_path.read_bytes())
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
        for state, record in checkpoints:
            method = record["training_config"]["method"]
            if "conditions" in report["models"].get(method, {}):
                print(f"Reusing completed {method}", flush=True)
                continue
            model = ResNet20(rotation_head="rotation_head.weight" in state)
            model.load_state_dict(state, strict=True)
            model.rotation_head = None
            model = model.to(runtime.device).eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            result = evaluate_fgsm(model, loader, runtime, args.batch_size)
            report["models"][method] = {**record, **result}
            report["updated_utc"] = utc_now()
            write_json(report_path, report)
            write_csv(output / "conditions.csv", report)
            print(f"{method}: " + ", ".join(f"{r['epsilon_255']:g}/255={r['accuracy']:.2%}" for r in result["conditions"]), flush=True)
        write_csv(output / "conditions.csv", report)
        return report_path
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--backend", choices=("cpu", "xla", "torchtpu"), default="cpu")
    parser.add_argument("--tpu-mount", default=DEFAULT_TPU_MOUNT)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--allow-pilot", action="store_true", help="Validation-only debug results; never final results")
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()
    print(f"FGSM report: {run(args)}")


if __name__ == "__main__":
    main()
