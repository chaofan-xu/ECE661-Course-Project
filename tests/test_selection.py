from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ece661.config import TrainConfig
from ece661.evaluation import completed_run
from ece661.models import ResNet20
from ece661.runtime import environment_info
from ece661.select_rotation import select
from ece661.train import save_checkpoint, write_json


class SelectionTests(unittest.TestCase):
    def make_run(self, root, method, parameter, score):
        name = f"{method}_{parameter}"
        path = root / name
        path.mkdir()
        config = TrainConfig(name=name, method=method,
                             rotation_weight=parameter if method == "rotation" else 0,
                             cutout_length=parameter if method == "cutout" else 0)
        write_json(path / "config.json", config.to_dict())
        meta = {"status": "completed", "completed_epochs": 160, "selection_eligible": True,
                "official_test_used": False, "split_sha256": "same-split", "best_val_accuracy": score,
                "precision": "float32", "environment": environment_info()}
        write_json(path / "metadata.json", meta)
        rows = [{"epoch": epoch, "train": {"samples": 44928},
                 "validation": {"samples": 5000, "accuracy": score}} for epoch in range(1, 161)]
        (path / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        save_checkpoint(path / "best.pt", {"schema_version": 1, "epoch": 1, "config": config.to_dict(),
                         "selection_eligible": True, "split_sha256": "same-split", "best_val_accuracy": score,
                         "history": rows[:1], "model": ResNet20(rotation_head=method == "rotation").state_dict(),
                         "rng": {"numpy": np.random.get_state()}})
        return path

    def test_selects_only_from_complete_comparable_runs_and_records_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rotation = [self.make_run(root, "rotation", 0.1, 0.8), self.make_run(root, "rotation", 0.5, 0.9)]
            cutout = [self.make_run(root, "cutout", 8, 0.82), self.make_run(root, "cutout", 16, 0.88)]
            output = select(rotation, cutout, root / "selected.json")
            config = TrainConfig.from_file(output)
            self.assertEqual((config.rotation_weight, config.cutout_length), (0.5, 16))
            self.assertFalse(config.is_pilot)
            evidence = json.loads(output.with_suffix(".selection.json").read_text())
            self.assertFalse(evidence["official_test_used"])
            self.assertEqual(evidence["config_sha256"], sha256(output.read_bytes()).hexdigest())
            self.assertEqual(len(evidence["candidates"]), 4)
            with self.assertRaises(FileExistsError):
                select(rotation, cutout, output)
            meta_path = rotation[0] / "metadata.json"
            meta = json.loads(meta_path.read_text())
            meta["status"] = "running"
            write_json(meta_path, meta)
            with self.assertRaisesRegex(ValueError, "completed formal"):
                select(rotation, cutout, root / "invalid.json")
            self.assertFalse((root / "invalid.json").exists())

    def test_rejects_partial_validation_or_mismatched_training_protocol(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rotation = [self.make_run(root, "rotation", 0.1, 0.8), self.make_run(root, "rotation", 0.5, 0.9)]
            cutout = [self.make_run(root, "cutout", 8, 0.82), self.make_run(root, "cutout", 16, 0.88)]
            config_path = rotation[0] / "config.json"
            config = json.loads(config_path.read_text())
            config["seed"] = 43
            write_json(config_path, config)
            with self.assertRaises(ValueError):
                select(rotation, cutout, root / "invalid.json")
            rows_path = cutout[0] / "metrics.jsonl"
            rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
            rows[-1]["validation"]["samples"] = 256
            rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                completed_run(cutout[0])


if __name__ == "__main__":
    unittest.main()
