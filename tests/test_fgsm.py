from argparse import Namespace
from dataclasses import replace
from hashlib import sha256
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

from ece661.attacks import classification_input_gradient, perturb
from ece661.config import TrainConfig
from ece661.evaluation import evaluation_dataset, selected_checkpoint
from ece661.fgsm import evaluate_fgsm, run as evaluate_run
from ece661.models import ResNet20
from ece661.objectives import cutout, rotation_objective
from ece661.runtime import Runtime
from ece661.train import evaluate, save_checkpoint, train_epoch, write_json


class PixelClassifier(nn.Module):
    def __init__(self, reverse=False):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(-1.0 if reverse else 1.0))

    def forward(self, pixels):
        value = self.scale * (pixels[:, 0, 0, 0] - 0.5)
        return torch.stack([value, -value], dim=1)


class FGSMTests(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)

    def test_attack_has_correct_sign_clipping_and_model_specific_gradients(self):
        model = PixelClassifier().eval()
        images = torch.full((2, 3, 32, 32), 0.5)
        images[:, 0, 0, 0] = torch.tensor([0.01, 0.99])
        labels = torch.tensor([0, 1])
        original = images.clone()
        with torch.no_grad():
            gradient = classification_input_gradient(model, images, labels)
        self.assertLess(gradient[0, 0, 0, 0], 0)
        self.assertGreater(gradient[1, 0, 0, 0], 0)
        attack = perturb(images, gradient, 8 / 255)
        self.assertEqual(float(attack[0, 0, 0, 0]), 0)
        self.assertEqual(float(attack[1, 0, 0, 0]), 1)
        self.assertLessEqual(float((attack - images).abs().max()), 8 / 255 + 1e-6)
        self.assertIsNone(model.scale.grad)
        self.assertTrue(torch.equal(images, original))
        self.assertTrue(torch.equal(perturb(images, gradient, 0), images))
        other_gradient = classification_input_gradient(PixelClassifier(True).eval(), images, labels)
        self.assertTrue(torch.equal(gradient.sign(), -other_gradient.sign()))
        with self.assertRaisesRegex(ValueError, "eval"):
            classification_input_gradient(model.train(), images, labels)

    def test_zero_epsilon_matches_clean_eval_and_tail_padding_is_excluded(self):
        images = torch.full((5, 3, 32, 32), 0.5)
        images[:, 0, 0, 0] = torch.tensor([0.6, 0.4, 0.501, 0.499, 0.8])
        labels = torch.tensor([0, 1, 0, 1, 1])  # Last image is initially wrong.
        loader = DataLoader(TensorDataset(images, labels), batch_size=4)
        model = PixelClassifier().eval()
        runtime = Runtime("cpu", 42)
        clean = evaluate(model, loader, runtime, 4)
        attacked = evaluate_fgsm(model, loader, runtime, 4)
        self.assertEqual(attacked["conditions"][0]["accuracy"], clean["accuracy"])
        self.assertAlmostEqual(attacked["conditions"][0]["loss"], clean["loss"], places=6)
        for row in attacked["conditions"]:
            self.assertEqual(row["samples"], 5)
            expected = perturb(images, classification_input_gradient(model, images, labels), row["epsilon"])
            self.assertEqual(row["correct"], int((model(expected).argmax(1) == labels).sum()))
        self.assertEqual(attacked["conditions"][-1]["clean_correct_fooled"], 2)
        self.assertEqual(attacked["conditions"][-1]["attack_success_on_clean_correct"], 0.5)

    def test_rotation_head_is_not_part_of_attack_and_bn_statistics_do_not_change(self):
        model = ResNet20(rotation_head=True).eval()
        images, labels = torch.rand(2, 3, 32, 32), torch.tensor([1, 2])
        before = {name: value.clone() for name, value in model.named_buffers()}
        with patch.object(model, "rotation_logits", side_effect=AssertionError("Attack uses classification only")):
            gradient = classification_input_gradient(model, images, labels)
        reference_images = images.clone().requires_grad_(True)
        expected, = torch.autograd.grad(F.cross_entropy(model(reference_images), labels, reduction="sum"), reference_images)
        torch.testing.assert_close(gradient, expected)
        for name, value in model.named_buffers():
            self.assertTrue(torch.equal(value, before[name]))
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_rotation_configs_and_cutout_order(self):
        root = Path(__file__).resolve().parents[1]
        for name, weight in (("rotation_w01.json", 0.1), ("rotation_w05.json", 0.5)):
            config = TrainConfig.from_file(root / "configs" / name)
            self.assertEqual(config.rotation_weight, weight)
            self.assertFalse(config.is_pilot)
            self.assertEqual((config.epochs, config.batch_size, config.seed, config.split_seed), (160, 128, 42, 661))
        with self.assertRaises(ValueError):
            TrainConfig.from_file(root / "configs/cutout_rotation.json")
        images, labels = torch.rand(2, 3, 32, 32), torch.tensor([1, 2])
        model = ResNet20(rotation_head=True)
        seen = []
        hook = model.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0].detach().clone()))
        config = TrainConfig(method="cutout_rotation", cutout_length=8, rotation_weight=0.1, batch_size=2)
        centers = torch.tensor([8, 24]).view(2, 1, 1)
        with patch("ece661.objectives.torch.randint", return_value=centers):
            expected = cutout(images, 8)
            result = train_epoch(model, DataLoader(TensorDataset(images, labels), batch_size=2),
                                 torch.optim.SGD(model.parameters(), lr=0.01), config, Runtime("cpu", 42))
        hook.remove()
        torch.testing.assert_close(seen[0], expected)
        self.assertGreater(result["auxiliary_loss"], 0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_test_partition_cannot_be_used_for_pilot(self):
        args = Namespace(batch_size=8, cpu_threads=1, max_samples=8, split="test", allow_pilot=True)
        with patch("ece661.fgsm.evaluation_dataset", side_effect=AssertionError("Must not open test")):
            with self.assertRaisesRegex(ValueError, "Official-test"):
                evaluate_run(args)

    def test_dataset_loader_opens_test_only_when_explicitly_requested(self):
        requests = []

        class FakeCIFAR:
            def __init__(self, root, train, transform, download):
                requests.append(train)
                size = 6 if train else 3
                self.data = np.zeros((size, 32, 32, 3), dtype=np.uint8)
                self.targets = list(range(size))

            def __len__(self):
                return len(self.targets)

        with tempfile.TemporaryDirectory() as folder:
            split = Path(folder) / "split.npz"
            np.savez(split, seed=np.int64(661))
            with patch("torchvision.datasets.CIFAR10", FakeCIFAR), patch(
                    "ece661.evaluation.load_or_create_split", return_value=(np.arange(4), np.array([4, 5]))):
                dataset, info = evaluation_dataset(folder, split, "validation")
                self.assertEqual(requests, [True])
                self.assertEqual(len(dataset), 2)
                self.assertFalse(info["official_test_used"])
                requests.clear()
                dataset, info = evaluation_dataset(folder, split, "test")
                self.assertEqual(requests, [True, False])
                self.assertEqual(len(dataset), 3)
                self.assertTrue(info["official_test_used"])

    def test_checkpoint_loading_and_evaluation_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            split = root / "split.npz"
            np.savez(split, seed=np.int64(661))
            split_hash = sha256(split.read_bytes()).hexdigest()
            config = TrainConfig(method="rotation", rotation_weight=0.1, epochs=2)
            checkpoint = root / "best.pt"
            save_checkpoint(checkpoint, {"schema_version": 1, "config": config.to_dict(), "epoch": 1,
                "selection_eligible": False, "split_sha256": split_hash, "best_val_accuracy": 0.2,
                "history": [{"epoch": 1, "validation": {"accuracy": 0.2}}],
                "model": ResNet20(rotation_head=True).state_dict(), "rng": {"numpy": np.random.get_state()}})
            with self.assertRaisesRegex(ValueError, "Pilot"):
                selected_checkpoint(checkpoint, split_hash)
            with self.assertRaisesRegex(ValueError, "different training splits"):
                selected_checkpoint(checkpoint, "bad", allow_pilot=True)
            args = Namespace(batch_size=2, cpu_threads=1, max_samples=None, split="validation", allow_pilot=True,
                backend="cpu", tpu_mount="/mnt/group", checkpoint=[checkpoint], split_path=split,
                data_root=root, output_dir=root / "eval")
            dataset = TensorDataset(torch.rand(3, 3, 32, 32), torch.tensor([1, 2, 3]))
            info = {"dataset": "cifar10_validation", "official_test_used": False,
                    "split_seed": 661, "split_sha256": split_hash, "samples_available": 3}
            with patch("ece661.fgsm.evaluation_dataset", return_value=(dataset, info)):
                report_path = evaluate_run(args)
                original = report_path.read_bytes()
                with patch("ece661.fgsm.evaluate_fgsm", side_effect=AssertionError("Do not reevaluate")):
                    evaluate_run(args)
                self.assertEqual(original, report_path.read_bytes())
                report = json.loads(original)
                self.assertTrue(report["protocol"]["pilot"])
                self.assertEqual(len(report["models"]["rotation"]["conditions"]), 5)
                args.batch_size = 4
                with self.assertRaisesRegex(ValueError, "settings changed"):
                    evaluate_run(args)
                self.assertFalse((args.output_dir / ".running.lock").exists())


if __name__ == "__main__":
    unittest.main()
