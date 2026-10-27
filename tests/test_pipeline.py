"""Scientific and recovery invariants of the shared training pipeline."""

from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from ece661.config import TrainConfig, learning_rate_for_epoch
from ece661.data import SyntheticCIFAR10, load_or_create_split
from ece661.models import CIFAR10_MEAN
from ece661.objectives import cutout, rotation_objective
from ece661.runtime import Runtime
from ece661.train import evaluate, run


class ConfigurationTests(unittest.TestCase):
    def test_learning_rate_changes_at_documented_epoch_boundaries(self):
        config = TrainConfig()
        for epoch, expected in ((1, 0.1), (79, 0.1), (80, 0.01), (119, 0.01), (120, 0.001), (160, 0.001)):
            with self.subTest(epoch=epoch):
                self.assertAlmostEqual(learning_rate_for_epoch(config, epoch), expected)

    def test_baseline_rejects_silent_regularization_and_unknown_config_keys(self):
        for parameters in ({"cutout_length": 8}, {"rotation_weight": 0.1}):
            with self.assertRaisesRegex(ValueError, "baseline"):
                TrainConfig(**parameters).validate()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps({"batch_szie": 8}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "known keys"):
                TrainConfig.from_file(path)


class ObjectiveTests(unittest.TestCase):
    def test_cutout_fills_one_exact_square_with_raw_channel_mean(self):
        images = torch.ones(2, 3, 32, 32)
        centers = torch.full((2, 1, 1), 16)
        with patch("ece661.objectives.torch.randint", return_value=centers):
            masked = cutout(images, 8)
        changed = (masked != images).any(dim=1)
        self.assertEqual(changed.sum(dim=(1, 2)).tolist(), [64, 64])
        expected = torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1).expand(2, 3, 8, 8)
        torch.testing.assert_close(masked[:, :, 12:20, 12:20], expected)
        self.assertTrue(torch.equal(images, torch.ones_like(images)))

    def test_rotation_uses_unrotated_classification_plus_mean_of_all_views(self):
        class ToySharedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 5), nn.Tanh())
                self.classifier = nn.Linear(5, 10)
                self.rotation_head = nn.Linear(5, 4)

            def forward(self, pixels):
                return self.classifier(self.backbone(pixels))

            def rotation_logits(self, pixels):
                return self.rotation_head(self.backbone(pixels))

        torch.manual_seed(19)
        model = ToySharedModel()
        images = torch.rand(2, 3, 32, 32)
        labels = torch.tensor([2, 7])
        config = TrainConfig(method="rotation", rotation_weight=0.5)
        result = rotation_objective(model, images, labels, config)
        views = torch.cat([torch.rot90(images, k, (2, 3)) for k in range(4)])
        angle_labels = torch.arange(4).repeat_interleave(2)
        classification = F.cross_entropy(model(images), labels)
        rotation = F.cross_entropy(model.rotation_logits(views), angle_labels)
        torch.testing.assert_close(result.loss, classification + 0.5 * rotation)
        torch.testing.assert_close(result.logits, model(images))
        result.loss.backward()
        for layer in (model.backbone[1], model.classifier, model.rotation_head):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.norm().item(), 0)


class EvaluationTests(unittest.TestCase):
    def test_padding_never_changes_validation_denominator_or_scores(self):
        class PixelClassifier(nn.Module):
            def forward(self, pixels):
                value = pixels[:, 0, 0, 0]
                return torch.stack([value, -value] + [torch.zeros_like(value)] * 8, dim=1)

        model = PixelClassifier().eval()
        images = torch.zeros(11, 3, 32, 32)
        images[:, 0, 0, 0] = torch.linspace(-1, 1, 11)
        labels = torch.arange(11) % 10
        loader = DataLoader(TensorDataset(images, labels), batch_size=8)
        metrics = evaluate(model, loader, Runtime("cpu", 42), batch_size=8)
        logits = model(images)
        self.assertEqual(metrics["samples"], 11)
        self.assertAlmostEqual(metrics["loss"], F.cross_entropy(logits, labels).item(), places=6)
        self.assertAlmostEqual(metrics["accuracy"], (logits.argmax(1) == labels).float().mean().item(), places=7)


class RecoveryTests(unittest.TestCase):
    def assert_nested_equal(self, expected, actual):
        if isinstance(expected, torch.Tensor):
            self.assertTrue(torch.equal(expected, actual))
        elif isinstance(expected, dict):
            self.assertEqual(expected.keys(), actual.keys())
            for key in expected:
                self.assert_nested_equal(expected[key], actual[key])
        elif isinstance(expected, (tuple, list)):
            self.assertEqual(len(expected), len(actual))
            for left, right in zip(expected, actual):
                self.assert_nested_equal(left, right)
        else:
            self.assertEqual(expected, actual)

    def test_epoch_resume_matches_continuous_cutout_training_exactly(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            config = TrainConfig(
                name="continuous", method="cutout", cutout_length=8,
                output_root=directory, epochs=2, batch_size=8, cpu_threads=1,
                synthetic=True, synthetic_train_size=16, synthetic_val_size=11,
                milestones=(2,),
            )
            continuous_dir = run(config)
            interrupted = replace(config, name="resumed", epochs=1)
            resumed_dir = run(interrupted)
            run(replace(interrupted, epochs=2), resume=True)
            continuous = torch.load(continuous_dir / "last.pt", map_location="cpu", weights_only=False)
            resumed = torch.load(resumed_dir / "last.pt", map_location="cpu", weights_only=False)
            self.assertEqual(continuous["epoch"], 2)
            self.assertEqual(resumed["epoch"], 2)
            self.assert_nested_equal(continuous["model"], resumed["model"])
            self.assert_nested_equal(continuous["optimizer"], resumed["optimizer"])
            for left, right in zip(continuous["history"], resumed["history"]):
                for phase in ("train", "validation"):
                    for metric in ("loss", "accuracy", "samples"):
                        self.assertEqual(left[phase][metric], right[phase][metric])
            metadata = json.loads((resumed_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "completed")
            self.assertFalse(metadata["official_test_used"])
            self.assertFalse(metadata["selection_eligible"])
            self.assertEqual(len((resumed_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()), 2)
            self.assertFalse((resumed_dir / ".running.lock").exists())
            with self.assertRaises(FileExistsError):
                run(config)
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                run(replace(interrupted, epochs=3, batch_size=4), resume=True)

    def test_training_failure_records_failed_status_and_releases_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            config = TrainConfig(
                name="failed", output_root=directory, epochs=1, batch_size=8,
                synthetic=True, synthetic_train_size=16, synthetic_val_size=11,
            )
            with patch("ece661.train.train_epoch", side_effect=RuntimeError("Injected training failure")):
                with self.assertRaisesRegex(RuntimeError, "Injected training failure"):
                    run(config)
            run_dir = Path(directory) / config.name
            metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
            failure = json.loads((run_dir / "failure.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "failed")
            self.assertEqual(metadata["error_type"], "RuntimeError")
            self.assertEqual(failure["status"], "failed")
            self.assertFalse((run_dir / ".running.lock").exists())

    def test_rejected_real_data_resume_preserves_archived_split_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            split_path = Path(directory) / "split.npz"
            targets = np.repeat(np.arange(10), 5_000)
            load_or_create_split(split_path, targets, seed=661)
            config = TrainConfig(
                name="real_data_guard", output_root=directory,
                data_root=directory, split_path=str(split_path),
                epochs=1, batch_size=8, cpu_threads=1,
            )
            datasets = (SyntheticCIFAR10(16, 661), SyntheticCIFAR10(11, 662))
            # Keep real split persistence/hash checks, substituting only image I/O
            # to avoid a network download or a full CIFAR training run.
            with patch("ece661.train.build_datasets", return_value=datasets):
                run_dir = run(config)
                archived_bytes = (run_dir / "split.npz").read_bytes()
                original_metadata = (run_dir / "metadata.json").read_bytes()
                split_path.unlink()
                load_or_create_split(split_path, targets, seed=662)
                self.assertNotEqual(split_path.read_bytes(), archived_bytes)
                with self.assertRaisesRegex(ValueError, "split changed"):
                    run(replace(config, epochs=2), resume=True)
            self.assertEqual((run_dir / "split.npz").read_bytes(), archived_bytes)
            self.assertEqual((run_dir / "metadata.json").read_bytes(), original_metadata)
            self.assertFalse((run_dir / ".running.lock").exists())

    def test_real_data_pilot_cannot_be_promoted_by_extending_to_160_epochs(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            split_path = Path(directory) / "split.npz"
            load_or_create_split(split_path, np.repeat(np.arange(10), 5_000), seed=661)
            config = TrainConfig(
                name="pilot_guard", output_root=directory,
                data_root=directory, split_path=str(split_path),
                epochs=1, batch_size=8, cpu_threads=1,
            )
            datasets = (SyntheticCIFAR10(16, 661), SyntheticCIFAR10(11, 662))
            with patch("ece661.train.build_datasets", return_value=datasets):
                run_dir = run(config)
                original_metadata = (run_dir / "metadata.json").read_bytes()
                with self.assertRaisesRegex(ValueError, "pilot cannot be promoted"):
                    run(replace(config, epochs=160), resume=True)
            self.assertEqual((run_dir / "metadata.json").read_bytes(), original_metadata)
            saved = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
            self.assertEqual(saved["epoch"], 1)
            self.assertFalse(saved["selection_eligible"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
