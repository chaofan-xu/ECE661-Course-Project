"""Strict, serializable run configuration shared by all methods."""

from dataclasses import asdict, dataclass, fields, replace
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class TrainConfig:
    name: str = "baseline_s42"
    method: str = "baseline"
    backend: str = "cpu"
    seed: int = 42
    split_seed: int = 661
    data_root: str = "data"
    split_path: str = "data/splits/cifar10_s661.npz"
    output_root: str = "runs"
    epochs: int = 160
    batch_size: int = 128
    learning_rate: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 0.0001
    milestones: tuple[int, ...] = (80, 120)
    lr_gamma: float = 0.1
    num_workers: int = 0
    cpu_threads: int = 4
    cutout_length: int = 0
    rotation_weight: float = 0.0
    mixup_alpha: float = 0.0
    download: bool = False
    synthetic: bool = False
    synthetic_train_size: int = 256
    synthetic_val_size: int = 131
    # Bounded pilots are explicitly distinguished from full runs in metadata.
    max_train_batches: int | None = None
    max_val_batches: int | None = None

    def validate(self):
        if self.backend not in {"cpu", "torchtpu", "xla"}:
            raise ValueError("backend must be cpu, torchtpu or xla")
        if not self.name or Path(self.name).name != self.name or self.name in {".", ".."} or any(c in self.name for c in "/\\:"):
            raise ValueError("name must be a single directory name")
        for key in ("epochs", "batch_size", "cpu_threads", "synthetic_train_size", "synthetic_val_size"):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("seed", "split_seed", "num_workers", "cutout_length"):
            value = getattr(self, key)
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        for key in ("learning_rate", "momentum", "weight_decay", "lr_gamma", "rotation_weight", "mixup_alpha"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{key} must be finite")
        if self.learning_rate <= 0 or not 0 < self.lr_gamma <= 1 or not 0 <= self.momentum < 1 or self.weight_decay < 0 or self.rotation_weight < 0 or self.mixup_alpha < 0:
            raise ValueError("invalid optimizer/loss parameters")
        if self.cutout_length > 32:
            raise ValueError("cutout_length must be <= 32")
        if any(type(m) is not int or m <= 0 for m in self.milestones) or list(self.milestones) != sorted(set(self.milestones)):
            raise ValueError("milestones must be strictly increasing positive epoch numbers")
        for key in ("download", "synthetic"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be boolean")
        for key in ("max_train_batches", "max_val_batches"):
            value = getattr(self, key)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{key} must be null or a positive integer")
        if self.synthetic and self.synthetic_train_size < self.batch_size:
            raise ValueError("synthetic_train_size must allow a full training batch")
        if self.method == "baseline" and (self.cutout_length or self.rotation_weight):
            raise ValueError("baseline cannot enable auxiliary regularization")
        if self.method == "cutout" and (not self.cutout_length or self.rotation_weight):
            raise ValueError("cutout requires cutout_length > 0 and rotation_weight = 0")
        if self.method == "mixup" and (self.mixup_alpha <= 0 or self.cutout_length or self.rotation_weight):
            raise ValueError("mixup requires mixup_alpha > 0, cutout_length = 0 and rotation_weight = 0")
        if self.method == "cutout_mixup" and (self.mixup_alpha <= 0 or not self.cutout_length or self.rotation_weight):
            raise ValueError("cutout_mixup requires mixup_alpha > 0, cutout_length > 0 and rotation_weight = 0; select parameters on validation first")
        if self.method == "rotation" and (self.rotation_weight <= 0 or self.cutout_length):
            raise ValueError("rotation requires rotation_weight > 0 and cutout_length = 0")
        if self.method == "cutout_rotation" and (not self.cutout_length or self.rotation_weight <= 0):
            raise ValueError("cutout_rotation requires both parameters")
        if self.method in {"baseline", "cutout", "rotation", "cutout_rotation"} and self.mixup_alpha:
            raise ValueError("Enable Mixup through its registered objective")
        return self

    @property
    def is_pilot(self):
        return self.synthetic or self.max_train_batches is not None or self.max_val_batches is not None or self.epochs != 160

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_file(cls, path):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        allowed = {f.name for f in fields(cls)}
        if not isinstance(raw, dict) or set(raw) - allowed:
            raise ValueError("configuration must be an object with known keys only")
        if "milestones" in raw:
            raw["milestones"] = tuple(raw["milestones"])
        return cls(**raw).validate()

    def override(self, **kwargs):
        return replace(self, **{key: value for key, value in kwargs.items() if value is not None}).validate()


def learning_rate_for_epoch(config, epoch):
    """Epochs are 1-based: the first reduced-LR epoch is epoch 80."""
    return config.learning_rate * config.lr_gamma ** sum(epoch >= m for m in config.milestones)
