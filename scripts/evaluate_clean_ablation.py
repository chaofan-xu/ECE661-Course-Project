"""Evaluate frozen sweep checkpoints on clean CIFAR-10 and reproduce their validation scores."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from ece661.models import ResNet20
from ece661.runtime import Runtime, environment_info
from ece661.train import write_json
from scripts.evaluate_corruptions import load_checkpoint, load_partition, make_loader, measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    split_hash = sha256(args.split_path.read_bytes()).hexdigest()
    with np.load(args.split_path, allow_pickle=False) as split:
        seed = int(split["seed"].item())
    runtime = Runtime("cpu", seed)
    batch_size = 128
    loaders = {}
    partitions = {}
    for part, expected in [("validation", 5000), ("test", 10000)]:
        images, labels = load_partition(args.data_root, args.split_path, seed, part)
        if len(labels) != expected:
            raise ValueError(f"Expected {expected} {part} examples, found {len(labels)}.")
        loaders[part] = make_loader(images, labels, batch_size)
        partitions[part] = {
            "samples": len(labels),
            "images_sha256": sha256(images.tobytes()).hexdigest(),
            "labels_sha256": sha256(labels.tobytes()).hexdigest(),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for checkpoint in args.checkpoint:
        record, weights = load_checkpoint(checkpoint, split_hash)
        config = record["training_config"]
        run = config["name"]
        if checkpoint.name != "best.pt" or run != checkpoint.parent.name:
            raise ValueError(f"Checkpoint path and training run do not match: {checkpoint}")
        model = ResNet20(rotation_head="rotation_head.weight" in weights)
        model.load_state_dict(weights)
        model.rotation_head = None
        model.to(runtime.device)
        scores = {part: measure(model, loader, runtime, batch_size) for part, loader in loaders.items()}
        if scores["validation"]["accuracy"] != record["checkpoint_validation_accuracy"]:
            raise ValueError(f"Best recorded validation accuracy could not be reproduced for {run}.")
        for part, metrics in scores.items():
            if metrics["samples"] != partitions[part]["samples"]:
                raise ValueError(f"Incomplete {part} evaluation for {run}.")
        result = {
            "run": run, "method": config["method"], "training_seed": config["seed"],
            "cutout_length": config["cutout_length"], "mixup_alpha": config["mixup_alpha"],
            "rotation_weight": config["rotation_weight"], "checkpoint_epoch": record["checkpoint_epoch"],
            "checkpoint_sha256": record["checkpoint_sha256"], "split_sha256": split_hash,
            "split_seed": seed, "backend": runtime.backend, "precision": "float32",
            "batch_size": batch_size, "packages": environment_info()["packages"],
            "partitions": partitions, "scores": scores,
        }
        write_json(args.output_dir / f"{run}.json", result)
        test = scores["test"]
        print(f"{run}: {test['correct']}/{test['samples']} ({test['accuracy']:.2%})", flush=True)


if __name__ == "__main__":
    main()
