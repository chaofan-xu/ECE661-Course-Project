"""Checkpoint and dataset loading for post-training evaluation."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from .config import TrainConfig
from .data import load_or_create_split


def read_checkpoint(path):
    """Load the shared trainer format using PyTorch's restricted unpickler.

    NumPy RNG allowlist follows the team's corruption evaluator. No arbitrary
    Python objects are accepted from checkpoints.
    """
    try:
        from numpy._core.multiarray import _reconstruct
    except ImportError:
        from numpy.core.multiarray import _reconstruct
    payload = Path(path).read_bytes()
    rng_types = [(_reconstruct, "numpy._core.multiarray._reconstruct"),
                 (_reconstruct, "numpy.core.multiarray._reconstruct"),
                 np.ndarray, np.dtype, type(np.dtype(np.uint32))]
    with torch.serialization.safe_globals(rng_types):
        saved = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    if saved.get("schema_version") != 1:
        raise ValueError("Unsupported checkpoint schema")
    return saved, sha256(payload).hexdigest()


def completed_run(path):
    """Require evidence of all 160 epochs; best.pt can precede the last epoch."""
    path = Path(path)
    config = TrainConfig.from_file(path / "config.json")
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    if (config.is_pilot or meta.get("status") != "completed"
            or meta.get("completed_epochs") != 160 or not meta.get("selection_eligible")
            or meta.get("official_test_used") is not False):
        raise ValueError(f"Expected a completed formal training run: {path}")
    if ([row["epoch"] for row in rows] != list(range(1, 161))
            or any(row["validation"]["samples"] != 5000 for row in rows)
            or any(row["train"]["samples"] != 44928 for row in rows)):
        raise ValueError(f"Incomplete full-epoch training/validation record: {path}")
    scores = [row["validation"]["accuracy"] for row in rows]
    if not all(np.isfinite(score) and 0 <= score <= 1 for score in scores):
        raise ValueError("Invalid validation accuracy")
    if meta["best_val_accuracy"] != max(scores):
        raise ValueError("Best validation accuracy disagrees with training history")
    return config, meta


def selected_checkpoint(path, split_hash, allow_pilot=False):
    path = Path(path)
    saved, digest = read_checkpoint(path)
    config = TrainConfig(**saved["config"]).validate()
    if config.method not in {"baseline", "cutout", "mixup", "rotation", "cutout_mixup", "cutout_rotation"}:
        raise ValueError("Unsupported evaluation method")
    if saved.get("split_sha256") != split_hash:
        raise ValueError("Checkpoint and evaluation use different training splits")
    history = saved["history"]
    if (not history or history[-1]["epoch"] != saved["epoch"]
            or history[-1]["validation"]["accuracy"] != saved["best_val_accuracy"]
            or max(row["validation"]["accuracy"] for row in history) != saved["best_val_accuracy"]):
        raise ValueError("Use the best-validation checkpoint")
    if not allow_pilot:
        if config.is_pilot or not saved.get("selection_eligible"):
            raise ValueError("Pilot checkpoint is not eligible for final evaluation")
        run_config, meta = completed_run(path.parent)
        if (run_config.to_dict() != config.to_dict()
                or meta["split_sha256"] != split_hash
                or meta["best_val_accuracy"] != saved["best_val_accuracy"]):
            raise ValueError("Checkpoint differs from completed run metadata")
    record = {"checkpoint": str(path.resolve()), "checkpoint_sha256": digest,
              "checkpoint_epoch": saved["epoch"], "training_config": config.to_dict(),
              "best_val_accuracy": saved["best_val_accuracy"],
              "selection_eligible": bool(saved.get("selection_eligible"))}
    return saved["model"], record


def evaluation_dataset(data_root, split_path, partition):
    """Validation is the default; test is opened only on an explicit test call."""
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import ToTensor
    if partition not in {"validation", "test"}:
        raise ValueError("Unknown evaluation partition")
    split_path = Path(split_path)
    original = split_path.read_bytes()
    with np.load(BytesIO(original), allow_pickle=False) as split:
        seed = int(split["seed"])
    training = CIFAR10(str(data_root), train=True, transform=ToTensor(), download=False)
    _, validation = load_or_create_split(split_path, training.targets, seed)
    if split_path.read_bytes() != original:
        raise ValueError("Split changed during evaluation")
    dataset = (Subset(training, validation.tolist()) if partition == "validation" else
               CIFAR10(str(data_root), train=False, transform=ToTensor(), download=False))
    # Hash actual image bytes and labels, not only the filesystem path.
    if partition == "validation":
        pixels = training.data[validation]
        labels = np.asarray(training.targets, dtype=np.int64)[validation]
    else:
        pixels = dataset.data
        labels = np.asarray(dataset.targets, dtype=np.int64)
    return dataset, {"dataset": f"cifar10_{partition}", "samples_available": len(dataset),
                     "official_test_used": partition == "test", "split_seed": seed,
                     "split_sha256": sha256(original).hexdigest(),
                     "images_sha256": sha256(pixels.tobytes()).hexdigest(),
                     "labels_sha256": sha256(labels.tobytes()).hexdigest()}
