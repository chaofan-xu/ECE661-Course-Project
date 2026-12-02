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
from ece661.objectives import cutout, mixup_objective, rotation_objective
from ece661.runtime import Runtime
from ece661.train import evaluate, require_shared_paths, run, train_epoch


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


    def test_mixup_rejects_missing_or_conflicting_parameters(self):
        for method, length in (("mixup", 0), ("cutout_mixup", 8)):
            valid = TrainConfig(method=method, cutout_length=length, mixup_alpha=0.2)
            valid.validate()
            for alpha in (0, -0.2, float("nan"), float("inf"), True):
                with self.subTest(method=method, alpha=alpha), self.assertRaises(ValueError):
                    replace(valid, mixup_alpha=alpha).validate()
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, method):
                replace(valid, rotation_weight=0.1).validate()
        with self.assertRaisesRegex(ValueError, "mixup"):
            TrainConfig(method="mixup", mixup_alpha=0.2, cutout_length=8).validate()
        with self.assertRaisesRegex(ValueError, "cutout_mixup"):
            TrainConfig(method="cutout_mixup", mixup_alpha=0.2).validate()
        with self.assertRaisesRegex(ValueError, "select parameters on validation first"):
            TrainConfig(method="cutout_mixup").validate()
        for method in ("baseline", "cutout", "rotation", "cutout_rotation"):
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "registered objective"):
                TrainConfig(method=method, cutout_length=8 if "cutout" in method else 0,
                            rotation_weight=0.1 if "rotation" in method else 0, mixup_alpha=0.2).validate()

    def test_mixup_configs_preserve_protocol_and_combination_requires_selection(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        for filename, alpha in (("mixup_alpha02.json", 0.2), ("mixup_alpha10.json", 1.0)):
            with self.subTest(filename=filename):
                config = TrainConfig.from_file(configs / filename)
                self.assertEqual((config.method, config.mixup_alpha, config.cutout_length), ("mixup", alpha, 0))
                self.assertEqual((config.seed, config.split_seed, config.epochs, config.batch_size), (42, 661, 160, 128))
                self.assertEqual((config.learning_rate, config.momentum, config.weight_decay, config.milestones),
                                 (0.1, 0.9, 0.0001, (80, 120)))
                self.assertFalse(config.is_pilot)
        combination = TrainConfig(**json.loads((configs / "cutout_mixup.json").read_text(encoding="utf-8")))
        self.assertEqual(combination.method, "cutout_mixup")
        for length in (8, 16):
            for alpha in (0.2, 1.0):
                with self.subTest(length=length, alpha=alpha):
                    selected = replace(combination, cutout_length=length, mixup_alpha=alpha).validate()
                    self.assertEqual((selected.seed, selected.split_seed, selected.epochs, selected.batch_size), (42, 661, 160, 128))
                    self.assertFalse(selected.is_pilot)


class TPUStorageTests(unittest.TestCase):
    def test_alternate_tpu_mount_must_be_mounted_and_contain_all_run_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            mount = Path(directory).resolve() / "drive"
            mount.mkdir()
            project = mount / "MyDrive" / "ece661-colab"
            config = TrainConfig(backend="xla", output_root=str(project / "runs"),
                                 data_root=str(project / "data"), split_path=str(project / "splits" / "split.npz"))
            with self.assertRaisesRegex(RuntimeError, "Mount persistent TPU storage"):
                require_shared_paths(config, mount)
            with patch("ece661.train.os.path.ismount", side_effect=lambda path: path == mount):
                require_shared_paths(config, mount)
                for key in ("output_root", "data_root", "split_path"):
                    with self.subTest(key=key), self.assertRaisesRegex(ValueError, f"TPU {key} must be inside"):
                        outside = mount / ".." / "local"
                        require_shared_paths(replace(config, **{key: str(outside)}), mount)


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

    def test_mixup_uses_one_weight_for_inputs_and_both_label_losses_and_gradients(self):
        torch.manual_seed(19)
        model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 10))
        images = torch.rand(3, 3, 32, 32, requires_grad=True)
        labels = torch.tensor([2, 7, 4])
        original_images, original_labels = images.detach().clone(), labels.clone()
        permutation = torch.tensor([2, 0, 1])
        for alpha in (0.2, 1.0):
            for weight in (0.0, 0.25, 1.0):
                with self.subTest(alpha=alpha, weight=weight):
                    model.zero_grad(set_to_none=True)
                    images.grad = None
                    seen = []
                    handle = model.register_forward_pre_hook(lambda _module, inputs: seen.append(inputs[0].detach()))
                    try:
                        with patch("ece661.objectives.np.random.beta", return_value=weight) as beta:
                            with patch("ece661.objectives.torch.randperm", return_value=permutation) as randperm:
                                result = mixup_objective(model, images, labels, TrainConfig(method="mixup", mixup_alpha=alpha))
                    finally:
                        handle.remove()
                    beta.assert_called_once_with(alpha, alpha)
                    randperm.assert_called_once_with(len(labels), device="cpu")
                    expected_images = weight * images + (1 - weight) * images[permutation]
                    torch.testing.assert_close(seen[0], expected_images)
                    logits = model(expected_images)
                    expected_loss = weight * F.cross_entropy(logits, labels) + (1 - weight) * F.cross_entropy(logits, labels[permutation])
                    torch.testing.assert_close(result.logits, logits)
                    torch.testing.assert_close(result.loss, expected_loss)
                    torch.testing.assert_close(result.classification_loss, expected_loss)
                    self.assertEqual(result.auxiliary_loss.item(), 0)
                    expected_gradients = torch.autograd.grad(expected_loss, (*model.parameters(), images))
                    result.loss.backward()
                    for parameter, expected_gradient in zip((*model.parameters(), images), expected_gradients):
                        torch.testing.assert_close(parameter.grad, expected_gradient)
                        self.assertTrue(torch.isfinite(parameter.grad).all())
                    self.assertGreater(model[1].weight.grad.abs().sum().item(), 0)
        torch.testing.assert_close(images, original_images)
        torch.testing.assert_close(labels, original_labels)

    def test_cutout_mixup_training_masks_before_mixing(self):
        images = torch.arange(2 * 3 * 32 * 32, dtype=torch.float32).reshape(2, 3, 32, 32) / (2 * 3 * 32 * 32)
        labels = torch.tensor([2, 7])
        masked = images.clone()
        fill = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
        masked[0, :, :8, :8] = fill
        masked[1, :, 20:28, 20:28] = fill
        expected_images = 0.25 * masked + 0.75 * masked.flip(0)
        model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 10))
        seen = []
        handle = model.register_forward_pre_hook(lambda _module, inputs: seen.append(inputs[0].detach()))
        config = TrainConfig(method="cutout_mixup", cutout_length=8, mixup_alpha=0.2, batch_size=2)
        runtime = Runtime("cpu", 42)
        loader = DataLoader(TensorDataset(images, labels), batch_size=2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        try:
            with patch("ece661.objectives.torch.randint", return_value=torch.tensor([4, 24]).view(2, 1, 1)):
                with patch("ece661.objectives.np.random.beta", return_value=0.25):
                    with patch("ece661.objectives.torch.randperm", return_value=torch.tensor([1, 0])):
                        metrics = train_epoch(model, loader, optimizer, config, runtime)
        finally:
            handle.remove()
        self.assertEqual(len(seen), 1)
        torch.testing.assert_close(seen[0], expected_images)
        self.assertEqual(metrics["samples"], 2)
        self.assertEqual(metrics["auxiliary_loss"], 0)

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
        with patch("ece661.objectives.np.random.beta", side_effect=AssertionError("Validation must not use Mixup")):
            with patch("ece661.train.cutout", side_effect=AssertionError("Validation must not use Cutout")):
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

    def test_epoch_resume_matches_continuous_regularized_training_exactly(self):
        for method, length, alpha in (("cutout", 8, 0.0), ("mixup", 0, 0.2),
                                      ("mixup", 0, 1.0), ("cutout_mixup", 8, 1.0)):
            with self.subTest(method=method, alpha=alpha):
                self.check_epoch_resume(method, length, alpha)

    def test_rotation_epoch_resume_matches_continuous_training(self):
        for method, length in (("rotation", 0), ("cutout_rotation", 8)):
            with self.subTest(method=method):
                self.check_epoch_resume(method, length, 0, rotation_weight=0.1)

    def check_epoch_resume(self, method, length, alpha, rotation_weight=0.0):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            config = TrainConfig(
                name="continuous", method=method, cutout_length=length, mixup_alpha=alpha,
                rotation_weight=rotation_weight,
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
