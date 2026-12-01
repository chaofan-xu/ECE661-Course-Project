import csv
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ece661.config import TrainConfig
from ece661.models import ResNet20
from ece661.train import save_checkpoint
from scripts import evaluate_corruptions


class CorruptionEvaluationTests(unittest.TestCase):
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

            def run(methods):
                argv = ["evaluate_corruptions.py", "--data-root", str(root), "--split-path", str(split),
                        "--output-dir", str(output), "--batch-size", "2",
                        "--checkpoint", *(checkpoints[method] for method in methods)]
                with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
                    evaluate_corruptions.main()

            def corrupt(images, name, severity, seed):
                return np.random.default_rng(seed).integers(0, 256, images.shape, dtype=np.uint8)

            initial = ("baseline", "cutout", "mixup", "cutout_mixup")
            remaining = ("rotation", "cutout_rotation")
            report_path = output / "report.json"
            with (patch.object(evaluate_corruptions, "load_validation", return_value=(clean, labels)),
                  patch.object(evaluate_corruptions, "evaluation_packages", return_value={}),
                  patch.object(evaluate_corruptions, "corrupt_images", side_effect=corrupt) as generate):
                run(initial)
                first = json.loads(report_path.read_text())
                self.assertEqual(set(first["models"]), set(initial))
                self.assertEqual(generate.call_count, 25)
                self.assertFalse(first["protocol"]["official_test_used"])
                self.assertEqual((output / "split.npz").read_bytes(), split.read_bytes())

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


if __name__ == "__main__":
    unittest.main()
