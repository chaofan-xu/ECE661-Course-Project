"""Evaluate selected models on shared corrupted CIFAR-10 validation or test images."""

import argparse
import csv
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
from statistics import mean
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from ece661.data import load_or_create_split
from ece661.models import ResNet20
from ece661.runtime import Runtime, environment_info
from ece661.train import DEFAULT_TPU_MOUNT, evaluate, require_tpu_mount, utc_now, write_json


METHODS = ("baseline", "cutout", "mixup", "rotation", "cutout_mixup", "cutout_rotation")
CORRUPTIONS = ("gaussian_noise", "shot_noise", "impulse_noise", "brightness", "contrast")
SEVERITIES = (1, 2, 3, 4, 5)
CONDITIONS = tuple((name, severity) for name in CORRUPTIONS for severity in SEVERITIES)
# Validation-only evaluator in commit 70d6075, in LF and CRLF checkouts.
LEGACY_VALIDATION_HASHES = {
    "23adef85e7442a4737ccd2aa4d4c163092be604089406fb74fae7e5432802dc0",
    "b2c45391a6870e4a6cf52cecaad542817b3be26fea686dc871cf6f9f713e88ec",
}


def load_partition(data_root, split_path, split_seed, partition):
    from torchvision.datasets import CIFAR10

    dataset = CIFAR10(str(data_root), train=True, download=False)
    _, indices = load_or_create_split(split_path, dataset.targets, split_seed)
    if partition == "validation":
        return dataset.data[indices], np.asarray(dataset.targets, dtype=np.int64)[indices]
    if partition != "test":
        raise ValueError(f"Unknown evaluation partition: {partition}")
    del dataset
    test = CIFAR10(str(data_root), train=False, download=False)
    if len(test.data) != 10_000 or len(test.targets) != 10_000:
        raise ValueError("Expected all 10,000 official CIFAR-10 test samples.")
    return test.data, np.asarray(test.targets, dtype=np.int64)


def load_checkpoint(path, split_hash):
    try:
        from numpy._core.multiarray import _reconstruct
    except ImportError:
        from numpy.core.multiarray import _reconstruct

    payload = path.read_bytes()
    # The shared trainer includes NumPy's uint32 RNG state in each checkpoint.
    rng_types = [
        (_reconstruct, "numpy._core.multiarray._reconstruct"),
        (_reconstruct, "numpy.core.multiarray._reconstruct"),
        np.ndarray, np.dtype, type(np.dtype(np.uint32)),
    ]
    with torch.serialization.safe_globals(rng_types):
        saved = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    if saved.get("schema_version") != 1 or not saved.get("selection_eligible"):
        raise ValueError(f"Expected a selection-eligible checkpoint: {path}")
    if saved.get("split_sha256") != split_hash:
        raise ValueError(f"Checkpoint uses a different validation split: {path}")
    best = saved["history"][-1]
    if best["epoch"] != saved["epoch"] or best["validation"]["accuracy"] != saved["best_val_accuracy"]:
        raise ValueError(f"Expected a best-validation checkpoint: {path}")
    if saved["config"]["method"] not in METHODS:
        raise ValueError(f"Unsupported checkpoint method: {path}")
    return {
        "checkpoint": str(path.resolve()),
        "checkpoint_sha256": sha256(payload).hexdigest(),
        "checkpoint_epoch": saved["epoch"],
        "checkpoint_validation_accuracy": saved["best_val_accuracy"],
        "training_config": saved["config"],
        "conditions": {},
    }, saved["model"]


def corrupt_images(images, name, severity, seed):
    from imagecorruptions import corrupt
    from skimage import util

    # Gaussian and shot noise use NumPy's legacy RNG. Impulse noise delegates
    # to scikit-image, which creates an independent generator without rng=.
    legacy_state = np.random.get_state()
    np.random.seed(seed)
    seeded_noise = partial(util.random_noise, rng=np.random.default_rng(seed))
    try:
        with patch.object(util, "random_noise", seeded_noise):
            return np.stack([corrupt(image, corruption_name=name, severity=severity) for image in images])
    finally:
        np.random.set_state(legacy_state)


def cached_images(output, report, key, clean, name, severity, seed):
    path = output / "images" / f"{key}.npy"
    previous = report["images"].get(key)
    # A crash may leave an image file without a committed provenance record.
    # Regenerate it from the requested split and seed before using it.
    cache_exists = path.is_file() and previous is not None
    images = np.load(path, allow_pickle=False) if cache_exists else corrupt_images(clean, name, severity, seed)
    if images.shape != clean.shape or images.dtype != np.uint8:
        raise ValueError(f"Unexpected shape or dtype for corrupted images: {path}")
    record = {
        "file": path.relative_to(output).as_posix(),
        "sha256": sha256(images.tobytes()).hexdigest(),
        "corruption": name,
        "severity": severity,
        "seed": seed,
    }
    if previous is not None and previous != record:
        raise ValueError(f"Corrupted images differ from the saved evaluation: {path}")
    if not cache_exists:
        temporary = path.with_suffix(".npy.tmp")
        with temporary.open("wb") as handle:
            np.save(handle, images, allow_pickle=False)
        temporary.replace(path)
    report["images"][key] = record
    return images


def make_loader(images, labels, batch_size):
    pixels = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().to(torch.float32).div_(255)
    dataset = TensorDataset(pixels, torch.from_numpy(labels))
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def measure(model, loader, runtime, batch_size):
    started = time.perf_counter()
    metrics = evaluate(model, loader, runtime, batch_size)
    metrics["correct"] = round(metrics["accuracy"] * metrics["samples"])
    metrics["seconds"] = time.perf_counter() - started
    return metrics


def summarize(record, clean_key="clean_validation"):
    scores = record["conditions"]
    average = mean(row["accuracy"] for row in scores.values())
    return {
        "mean_accuracy": average,
        "clean_accuracy_drop": record[clean_key]["accuracy"] - average,
        "by_corruption": {name: mean(scores[f"{name}_s{s}"]["accuracy"] for s in SEVERITIES)
                          for name in CORRUPTIONS},
        "by_severity": {str(s): mean(scores[f"{name}_s{s}"]["accuracy"] for name in CORRUPTIONS)
                        for s in SEVERITIES},
    }


def write_conditions_csv(output, report):
    path = output / "conditions.csv"
    temporary = path.with_suffix(".csv.tmp")
    fields = ("method", "run_name", "corruption", "severity", "accuracy", "correct", "samples",
              "loss", "seconds", "image_sha256")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for method, model in report["models"].items():
            for key, metrics in model["conditions"].items():
                image = report["images"][key]
                writer.writerow({
                    "method": method, "run_name": model["training_config"]["name"],
                    "corruption": image["corruption"], "severity": image["severity"],
                    "image_sha256": image["sha256"], **metrics,
                })
    temporary.replace(path)


def evaluation_packages():
    import cv2

    packages = environment_info()["packages"]
    packages.update({name: version(name) for name in ("imagecorruptions", "scikit-image", "scipy", "Pillow", "setuptools")})
    packages["opencv"] = cv2.__version__
    return packages


def evaluate_checkpoints(args, output):
    started_utc = utc_now()
    started = time.perf_counter()
    partition = args.split
    dataset_name = f"cifar10_{partition}"
    clean_key = f"clean_{partition}"
    report_path = output / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else None
    if report is not None and report["protocol"]["dataset"] != dataset_name:
        raise ValueError("Evaluation partition differs from this report. Use a new output directory.")
    split_bytes = args.split_path.read_bytes()
    split_hash = sha256(split_bytes).hexdigest()
    with np.load(BytesIO(split_bytes), allow_pickle=False) as split:
        split_seed = int(split["seed"].item())
    clean, labels = load_partition(args.data_root, args.split_path, split_seed, partition)
    if args.split_path.read_bytes() != split_bytes:
        raise ValueError("The validation split changed while it was being read.")

    runtime = Runtime(args.backend, split_seed)
    source = Path(__file__).read_bytes()
    protocol = {
        "dataset": dataset_name,
        "official_test_used": partition == "test",
        "split_seed": split_seed,
        "split_sha256": split_hash,
        "clean_images_sha256": sha256(clean.tobytes()).hexdigest(),
        "labels_sha256": sha256(labels.tobytes()).hexdigest(),
        "samples": len(labels),
        "corruptions": list(CORRUPTIONS),
        "severities": list(SEVERITIES),
        "corruption_seed": args.corruption_seed,
        "batch_size": args.batch_size,
        "backend": runtime.backend,
        "device": str(runtime.device),
        "precision": "float32",
        "xla_mat_mul_precision": runtime.xla_mat_mul_precision,
        "packages": evaluation_packages(),
        "evaluator_sha256": sha256(source).hexdigest(),
    }
    snapshot = output / "evaluate_corruptions.py"
    if report is not None:
        saved_protocol = dict(report["protocol"])
        saved_hash = saved_protocol["evaluator_sha256"]
        if (partition == "validation" and saved_hash in LEGACY_VALIDATION_HASHES
                and snapshot.is_file() and sha256(snapshot.read_bytes()).hexdigest() == saved_hash):
            # Keep the original source snapshot and record the new evaluator per session.
            for session in report.get("completed_sessions", []):
                if session.get("evaluator_sha256", saved_hash) not in (saved_hash, protocol["evaluator_sha256"]):
                    raise ValueError("A prior session used a different evaluator. Use a new output directory.")
            saved_protocol["evaluator_sha256"] = protocol["evaluator_sha256"]
            snapshot = output / f"evaluate_corruptions_{protocol['evaluator_sha256']}.py"
        if report.get("schema_version") != 1 or saved_protocol != protocol:
            raise ValueError("Evaluation settings or split differ from this report. Use a new output directory.")
    else:
        report = {"schema_version": 1, "created_utc": utc_now(), "protocol": protocol, "images": {}, "models": {}}

    active_models = {}
    requested = set()
    for path in args.checkpoint:
        record, state = load_checkpoint(path, split_hash)
        method = record["training_config"]["method"]
        if method in requested:
            raise ValueError(f"Expected one selected checkpoint for {method}.")
        requested.add(method)
        previous = report["models"].setdefault(method, record)
        if previous["checkpoint_sha256"] != record["checkpoint_sha256"]:
            raise ValueError(f"This report already uses a different checkpoint for {method}.")
        if clean_key not in previous or len(previous["conditions"]) < len(CONDITIONS):
            model = ResNet20(rotation_head="rotation_head.weight" in state)
            model.load_state_dict(state)
            model.rotation_head = None
            active_models[method] = model.to(runtime.device)

    (output / "images").mkdir(exist_ok=True)
    archived_split = output / "split.npz"
    if archived_split.is_file() and archived_split.read_bytes() != split_bytes:
        raise ValueError(f"Archived validation split differs: {archived_split}")
    if not archived_split.exists():
        temporary = archived_split.with_suffix(".npz.tmp")
        temporary.write_bytes(split_bytes)
        temporary.replace(archived_split)
    if snapshot.exists() and snapshot.read_bytes() != source:
        raise ValueError(f"Archived evaluator differs from the running source: {snapshot}")
    if not snapshot.exists():
        snapshot.write_bytes(source)

    clean_loader = make_loader(clean, labels, args.batch_size)
    for method, model in active_models.items():
        record = report["models"][method]
        if clean_key not in record:
            record[clean_key] = measure(model, clean_loader, runtime, args.batch_size)
    write_json(report_path, report)

    for index, (name, severity) in enumerate(CONDITIONS):
        key = f"{name}_s{severity}"
        pending = [method for method in active_models if key not in report["models"][method]["conditions"]]
        if not pending:
            continue
        seed = int(np.random.SeedSequence([args.corruption_seed, index]).generate_state(1)[0])
        images = cached_images(output, report, key, clean, name, severity, seed)
        loader = make_loader(images, labels, args.batch_size)
        for method in pending:
            record = report["models"][method]
            record["conditions"][key] = measure(active_models[method], loader, runtime, args.batch_size)
        write_json(report_path, report)
        print(f"{name} severity {severity} | evaluated {', '.join(pending)}", flush=True)

    for method, record in report["models"].items():
        if len(record["conditions"]) == len(CONDITIONS):
            record["summary"] = summarize(record, clean_key)
            print(f"{method}: mean corrupted {partition} accuracy {record['summary']['mean_accuracy']:.2%}", flush=True)
    finished_utc = utc_now()
    report.setdefault("completed_sessions", []).append({
        "started_utc": started_utc, "finished_utc": finished_utc,
        "methods": sorted(requested), "seconds": time.perf_counter() - started,
        "evaluator_sha256": protocol["evaluator_sha256"],
    })
    report["updated_utc"] = finished_utc
    write_json(report_path, report)
    write_conditions_csv(output, report)
    return report_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation",
                        help="Use test for the final evaluation after validation-based selection.")
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "xla", "torchtpu"), default="cpu")
    parser.add_argument("--tpu-mount", default=DEFAULT_TPU_MOUNT)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--corruption-seed", type=int, default=661)
    args = parser.parse_args()
    if args.batch_size < 1 or args.corruption_seed < 0:
        parser.error("Use a positive batch size and a nonnegative corruption seed.")
    if not args.split_path.is_file():
        parser.error("Use the existing shared validation split at --split-path.")
    if args.backend != "cpu":
        require_tpu_mount(args.tpu_mount, output_dir=args.output_dir,
                          data_root=args.data_root, split_path=args.split_path)

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".running.lock"
    with lock.open("x"):
        pass
    try:
        report = evaluate_checkpoints(args, output)
        print(f"{args.split.capitalize()} corruption report saved to {report}", flush=True)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
