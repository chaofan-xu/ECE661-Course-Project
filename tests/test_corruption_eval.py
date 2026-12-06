import csv
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ece661.config import TrainConfig
from ece661.models import ResNet20
from ece661.train import save_checkpoint
from scripts import evaluate_corruptions


class CorruptionEvaluationTests(unittest.TestCase):
    def test_test_partition_reads_the_whole_official_set_without_train_indices(self):
        training = SimpleNamespace(data=np.zeros((3, 1, 1, 3), dtype=np.uint8), targets=[1, 2, 3])
        testing = SimpleNamespace(data=np.full((10_000, 1, 1, 3), 12, dtype=np.uint8),
                                  targets=np.arange(10_000) % 10)
        with (patch("torchvision.datasets.CIFAR10", side_effect=[training, training, testing]) as dataset,
              patch.object(evaluate_corruptions, "load_or_create_split",
                           return_value=(np.array([0, 2]), np.array([1])))):
            validation, val_labels = evaluate_corruptions.load_partition("data", "split.npz", 661, "validation")
            self.assertEqual(len(validation), 1)
            self.assertEqual(val_labels.tolist(), [2])
            self.assertEqual(dataset.call_count, 1)
            images, labels = evaluate_corruptions.load_partition("data", "split.npz", 661, "test")
            self.assertIs(images, testing.data)
            np.testing.assert_array_equal(labels, testing.targets)
            self.assertEqual([call.kwargs["train"] for call in dataset.call_args_list], [True, True, False])
            self.assertTrue(all(not call.kwargs["download"] for call in dataset.call_args_list))

    def test_rotation_models_reuse_the_saved_corrupted_images(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            split = root / "split.npz"
            np.savez(split, seed=np.int64(661))
            split_hash = sha256(split.read_bytes()).hexdigest()
            clean = np.full((3, 32, 32, 3), 128, dtype=np.uint8)
            labels = np.array([0, 1, 2], dtype=np.int64)
            output = root / "evaluation"
            checkpoints = {}
            for method in evaluate_corruptions.METHODS:
                config = TrainConfig(
                    name=f"{method}_s42", method=method,
                    cutout_length=16 if method.startswith("cutout") else 0,
                    mixup_alpha=1.0 if "mixup" in method else 0,
                    rotation_weight=0.1 if "rotation" in method else 0,
                ).validate()
                checkpoint = root / method / "best.pt"
                checkpoint.parent.mkdir()
                save_checkpoint(checkpoint, {
                    "schema_version": 1, "selection_eligible": True, "split_sha256": split_hash,
                    "config": config.to_dict(), "epoch": 7, "best_val_accuracy": 0.5,
                    "history": [{"epoch": 7, "validation": {"accuracy": 0.5}}],
                    "model": ResNet20(rotation_head=config.rotation_weight > 0).state_dict(),
                    "rng": {"numpy": np.random.get_state()},
                })
                checkpoints[method] = str(checkpoint)

            def run(methods, partition=None, destination=output):
                argv = ["evaluate_corruptions.py", "--data-root", str(root), "--split-path", str(split),
                        "--output-dir", str(destination), "--batch-size", "2",
                        "--checkpoint", *(checkpoints[method] for method in methods)]
                if partition:
                    argv.extend(["--split", partition])
                with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
                    evaluate_corruptions.main()

            def corrupt(images, name, severity, seed):
                return np.random.default_rng(seed).integers(0, 256, images.shape, dtype=np.uint8)

            initial = ("baseline", "cutout", "mixup", "cutout_mixup")
            remaining = ("rotation", "cutout_rotation")
            report_path = output / "report.json"
            with (patch.object(evaluate_corruptions, "load_partition", return_value=(clean, labels)) as load,
                  patch.object(evaluate_corruptions, "evaluation_packages", return_value={}),
                  patch.object(evaluate_corruptions, "corrupt_images", side_effect=corrupt) as generate):
                run(initial)
                first = json.loads(report_path.read_text())
                self.assertEqual(set(first["models"]), set(initial))
                self.assertEqual(generate.call_count, 25)
                self.assertFalse(first["protocol"]["official_test_used"])
                self.assertEqual((output / "split.npz").read_bytes(), split.read_bytes())
                with self.assertRaisesRegex(ValueError, "partition differs"):
                    run(initial, "test")
                self.assertEqual(load.call_count, 1)

                cache_file = output / first["images"]["gaussian_noise_s1"]["file"]
                original = cache_file.read_bytes()
                changed = np.load(cache_file, allow_pickle=False)
                changed[0, 0, 0, 0] ^= 1
                np.save(cache_file, changed, allow_pickle=False)
                with self.assertRaisesRegex(ValueError, "Corrupted images differ"):
                    run(remaining)
                self.assertFalse((output / ".running.lock").exists())
                cache_file.write_bytes(original)

                run(remaining)
                final = json.loads(report_path.read_text())
                self.assertEqual(generate.call_count, 25)
                self.assertEqual(first["images"], final["images"])
                self.assertEqual(set(final["models"]), set(evaluate_corruptions.METHODS))
                for method in initial:
                    self.assertEqual(first["models"][method], final["models"][method])
                for model in final["models"].values():
                    self.assertEqual(model["clean_validation"]["samples"], 3)
                    self.assertEqual(len(model["conditions"]), 25)
                    self.assertTrue(all(row["samples"] == 3 for row in model["conditions"].values()))
                    self.assertEqual(model["summary"]["mean_accuracy"],
                                     mean(row["accuracy"] for row in model["conditions"].values()))

                with (output / "conditions.csv").open(newline="") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), 150)
                for row in rows:
                    condition = f"{row['corruption']}_s{row['severity']}"
                    self.assertEqual(row["image_sha256"], final["images"][condition]["sha256"])

                test_output = root / "test_evaluation"
                (test_output / "images").mkdir(parents=True)
                orphan = test_output / "images" / "gaussian_noise_s1.npy"
                np.save(orphan, np.zeros_like(clean))
                run(evaluate_corruptions.METHODS, "test", test_output)
                self.assertEqual(generate.call_count, 50)
                self.assertTrue(np.any(np.load(orphan)))
                test_report = json.loads((test_output / "report.json").read_text())
                self.assertEqual(test_report["protocol"]["dataset"], "cifar10_test")
                self.assertTrue(test_report["protocol"]["official_test_used"])
                for model in test_report["models"].values():
                    self.assertIn("clean_test", model)
                    self.assertNotIn("clean_validation", model)
                with (test_output / "conditions.csv").open(newline="") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), 150)
                self.assertEqual(len({(r["method"], r["corruption"], r["severity"]) for r in rows}), 150)
                with self.assertRaisesRegex(ValueError, "partition differs"):
                    run(initial, destination=test_output)

                # Simulate an archived validation run from before the split option.
                legacy_source = b"old validation evaluator bytes"
                legacy_hash = sha256(legacy_source).hexdigest()
                final["protocol"]["evaluator_sha256"] = legacy_hash
                (output / "evaluate_corruptions.py").write_bytes(legacy_source)
                report_path.write_text(json.dumps(final))
                with patch.object(evaluate_corruptions, "LEGACY_VALIDATION_HASHES", {legacy_hash}):
                    run(initial)
                resumed = json.loads(report_path.read_text())
                new_hash = resumed["completed_sessions"][-1]["evaluator_sha256"]
                self.assertEqual(resumed["protocol"]["evaluator_sha256"], legacy_hash)
                self.assertEqual(sha256((output / f"evaluate_corruptions_{new_hash}.py").read_bytes()).hexdigest(),
                                 new_hash)


if __name__ == "__main__":
    unittest.main()
