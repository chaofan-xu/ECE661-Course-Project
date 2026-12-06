"""Training/validation data with a saved, independently seeded CIFAR-10 split.

No helper in this module opens the official test partition. Augmentations leave
pixels in [0, 1]; normalization happens inside the shared model.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.utils.data import Dataset, Subset


SPLIT_SCHEMA_VERSION = 1


def _targets_array(targets) -> np.ndarray:
    labels = np.asarray(targets)
    if labels.ndim != 1 or len(labels) != 50_000:
        raise ValueError("Expected the 50,000 official CIFAR-10 training labels.")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("CIFAR-10 labels must be integers.")
    labels = labels.astype(np.int64, copy=False)
    if not np.array_equal(np.unique(labels), np.arange(10)):
        raise ValueError("Expected CIFAR-10 class labels 0 through 9.")
    if not np.array_equal(np.bincount(labels, minlength=10), np.full(10, 5_000)):
        raise ValueError("Expected 5,000 training examples for every CIFAR-10 class.")
    return labels


def labels_fingerprint(targets) -> str:
    """Hash labels in a platform-independent byte representation."""
    labels = _targets_array(targets)
    return hashlib.sha256(labels.astype("<i8").tobytes()).hexdigest()


def _validate_indices(train: np.ndarray, validation: np.ndarray, labels: np.ndarray) -> None:
    for name, indices, expected_size, per_class in (
        ("train", train, 45_000, 4_500),
        ("validation", validation, 5_000, 500),
    ):
        if indices.ndim != 1 or len(indices) != expected_size:
            raise ValueError(f"Invalid {name} split length; expected {expected_size}.")
        if not np.issubdtype(indices.dtype, np.integer):
            raise ValueError(f"{name} split indices must be integers.")
        if (indices < 0).any() or (indices >= len(labels)).any():
            raise ValueError(f"{name} split contains out-of-range indices.")
        if len(np.unique(indices)) != expected_size:
            raise ValueError(f"{name} split contains duplicate indices.")
        if not np.array_equal(np.bincount(labels[indices], minlength=10), np.full(10, per_class)):
            raise ValueError(f"{name} split is not stratified as specified.")
    if not np.array_equal(np.sort(np.concatenate((train, validation))), np.arange(len(labels))):
        raise ValueError("Train/validation splits overlap or do not cover the training partition.")


def make_split(targets, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic 45k/5k indices with 500 validation images per class."""
    labels = _targets_array(targets)
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for class_id in range(10):
        indices = rng.permutation(np.flatnonzero(labels == class_id))
        validation.append(indices[:500])
        train.append(indices[500:])
    train_indices = rng.permutation(np.concatenate(train)).astype(np.int64)
    validation_indices = rng.permutation(np.concatenate(validation)).astype(np.int64)
    _validate_indices(train_indices, validation_indices, labels)
    return train_indices, validation_indices


def load_or_create_split(path, targets, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Persist split metadata and reject mismatches, corruption or wrong seeds.

    Writes use a temporary file and atomic rename. Identical labels and seed
    produce identical indices even if two initial preparations happen together.
    """
    split_path = Path(path)
    labels = _targets_array(targets)
    fingerprint = labels_fingerprint(labels)
    if split_path.exists():
        try:
            with np.load(split_path, allow_pickle=False) as saved:
                if int(saved["schema_version"].item()) != SPLIT_SCHEMA_VERSION:
                    raise ValueError("Unsupported saved split schema.")
                if int(saved["seed"].item()) != seed:
                    raise ValueError("Saved split seed differs from the configured split seed.")
                if str(saved["labels_sha256"].item()) != fingerprint:
                    raise ValueError("Saved split does not match the dataset labels/order.")
                train = saved["train_indices"].copy()
                validation = saved["validation_indices"].copy()
            _validate_indices(train, validation, labels)
            # Metadata and class counts alone do not catch arbitrary reordered
            # partitions, so verify the complete deterministic seed assignment.
            expected_train, expected_validation = make_split(labels, seed)
            if not np.array_equal(train, expected_train) or not np.array_equal(validation, expected_validation):
                raise ValueError("Saved split indices do not match the recorded split seed.")
            return train, validation
        except (KeyError, OSError, EOFError) as exc:
            raise ValueError(f"Cannot read valid split metadata from {split_path}.") from exc

    train, validation = make_split(labels, seed)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=split_path.parent, suffix=".npz", delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(
                handle,
                schema_version=np.int64(SPLIT_SCHEMA_VERSION),
                seed=np.int64(seed),
                labels_sha256=np.asarray(fingerprint),
                train_indices=train,
                validation_indices=validation,
            )
        os.replace(temporary, split_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return train, validation


def build_datasets(data_root, split_path, split_seed: int, download: bool = False):
    """Construct augmented training and deterministic validation views only."""
    # Torchvision is optional for synthetic smoke checks; import on real data use.
    from torchvision import datasets, transforms

    train_transform = transforms.Compose(
        [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor()]
    )
    validation_transform = transforms.ToTensor()
    training = datasets.CIFAR10(str(data_root), train=True, transform=train_transform, download=download)
    validation = datasets.CIFAR10(str(data_root), train=True, transform=validation_transform, download=False)
    train_indices, validation_indices = load_or_create_split(split_path, training.targets, split_seed)
    return Subset(training, train_indices.tolist()), Subset(validation, validation_indices.tolist())


class SyntheticCIFAR10(Dataset):
    """Deterministic in-memory random pixels for pipeline checks, never results."""

    def __init__(self, size: int, seed: int):
        if size <= 0:
            raise ValueError("Synthetic dataset size must be positive.")
        generator = torch.Generator().manual_seed(seed)
        self.images = torch.rand((size, 3, 32, 32), generator=generator)
        self.targets = torch.arange(size, dtype=torch.long) % 10

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index):
        return self.images[index], self.targets[index]
