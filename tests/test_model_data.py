"""Scientific invariants of the architecture and train/validation separation."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from ece661.data import SyntheticCIFAR10, build_datasets, load_or_create_split, make_split
from ece661.models import CIFAR10_MEAN, CIFAR10_STD, ResNet20


class ModelTests(unittest.TestCase):
    def test_resnet20_structure_and_gradients(self):
        torch.manual_seed(7)
        model = ResNet20(rotation_head=True).eval()
        self.assertEqual(sum(isinstance(module, nn.Conv2d) for module in model.modules()), 19)
        pixels = torch.rand(2, 3, 32, 32, requires_grad=True)
        logits = model(pixels)
        self.assertEqual(logits.shape, (2, 10))
        self.assertEqual(model.rotation_logits(pixels).shape, (2, 4))
        nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
        self.assertTrue(torch.isfinite(pixels.grad).all())
        self.assertGreater(pixels.grad.abs().sum().item(), 0)

    def test_normalization_occurs_inside_model(self):
        model = ResNet20().eval()
        pixels = torch.rand(1, 3, 32, 32)
        seen = []
        handle = model.conv1.register_forward_pre_hook(lambda _module, inputs: seen.append(inputs[0].detach()))
        with torch.no_grad():
            model(pixels)
        handle.remove()
        expected = (pixels - torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1)) / torch.tensor(CIFAR10_STD).view(1, 3, 1, 1)
        torch.testing.assert_close(seen[0], expected)
        with self.assertRaisesRegex(RuntimeError, "rotation_head=True"):
            model.rotation_logits(pixels)

    def test_xla_eval_batchnorm_matches_native_eval_and_gradients(self):
        torch.manual_seed(19)
        native = nn.BatchNorm2d(64).eval()
        with torch.no_grad():
            native.running_mean.copy_(torch.randn(64))
            native.running_var.copy_(torch.rand(64) + 0.25)
            native.weight.copy_(torch.randn(64))
            native.bias.copy_(torch.randn(64))

        batch_norm = ResNet20().stage3[-1].bn2.eval()
        batch_norm.load_state_dict(native.state_dict(), strict=True)
        inputs = torch.randn(2, 64, 5, 7, requires_grad=True)
        grad_output = torch.randn_like(inputs)
        expected = native(inputs)
        actual = batch_norm._eval_with_running_stats(inputs)
        torch.testing.assert_close(actual, expected)
        expected_grads = torch.autograd.grad(expected, (inputs, native.weight, native.bias), grad_output)
        actual_grads = torch.autograd.grad(actual, (inputs, batch_norm.weight, batch_norm.bias), grad_output)
        torch.testing.assert_close(actual_grads, expected_grads)


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.targets = np.repeat(np.arange(10), 5_000)

    def test_exact_stratification_disjointness_and_reproducibility(self):
        train, validation = make_split(self.targets, seed=23)
        self.assertEqual(len(train), 45_000)
        self.assertEqual(len(validation), 5_000)
        np.testing.assert_array_equal(np.bincount(self.targets[validation]), np.full(10, 500))
        self.assertEqual(len(np.intersect1d(train, validation)), 0)
        repeated = make_split(self.targets, seed=23)
        np.testing.assert_array_equal(train, repeated[0])
        np.testing.assert_array_equal(validation, repeated[1])
        self.assertFalse(np.array_equal(validation, make_split(self.targets, seed=24)[1]))

    def test_persisted_split_rejects_mismatched_seed_labels_and_indices(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.npz"
            original = load_or_create_split(path, self.targets, seed=23)
            loaded = load_or_create_split(path, self.targets, seed=23)
            np.testing.assert_array_equal(original[0], loaded[0])
            with self.assertRaisesRegex(ValueError, "seed"):
                load_or_create_split(path, self.targets, seed=24)
            with self.assertRaisesRegex(ValueError, "labels/order"):
                load_or_create_split(path, self.targets[::-1], seed=23)
            with np.load(path) as archive:
                payload = {key: archive[key].copy() for key in archive.files}
            payload["validation_indices"][0] = payload["validation_indices"][1]
            np.savez_compressed(path, **payload)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_or_create_split(path, self.targets, seed=23)

    def test_training_helpers_never_request_test_partition(self):
        calls = []

        class FakeCIFAR10:
            def __init__(fake_self, root, train, transform, download):
                calls.append(train)
                fake_self.targets = self.targets

            def __len__(fake_self):
                return 50_000

        with tempfile.TemporaryDirectory() as directory:
            with patch("torchvision.datasets.CIFAR10", FakeCIFAR10):
                train, validation = build_datasets(directory, Path(directory) / "split.npz", split_seed=23)
            self.assertEqual((len(train), len(validation)), (45_000, 5_000))
        self.assertEqual(calls, [True, True])

    def test_synthetic_data_is_deterministic_and_raw_pixels(self):
        first, second = SyntheticCIFAR10(12, 9), SyntheticCIFAR10(12, 9)
        torch.testing.assert_close(first[0][0], second[0][0])
        self.assertTrue(((first.images >= 0) & (first.images <= 1)).all())
        self.assertEqual(first[11][1].item(), 1)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
