"""Generate Cutout + Rotation parameters from completed validation comparisons."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from .evaluation import completed_run, selected_checkpoint
from .train import utc_now, write_json


def select(rotation_runs, cutout_runs, output):
    candidates = []
    expected = {"rotation": ("rotation_weight", {0.1, 0.5}), "cutout": ("cutout_length", {8, 16})}
    common = None
    split_hash = None
    for method, paths in (("rotation", rotation_runs), ("cutout", cutout_runs)):
        field, values = expected[method]
        seen = set()
        for path in paths:
            config, meta = completed_run(path)
            if config.method != method or getattr(config, field) not in values:
                raise ValueError(f"Expected {method} settings {values}")
            if getattr(config, field) in seen:
                raise ValueError("Both distinct standalone settings are required")
            seen.add(getattr(config, field))
            # Match the scientific protocol and numerical environment, while
            # allowing separate Drive paths and machine names.
            protocol = {key: getattr(config, key) for key in
                        ("seed", "split_seed", "epochs", "batch_size", "learning_rate", "momentum",
                         "weight_decay", "milestones", "lr_gamma", "backend")}
            protocol.update(packages=meta["environment"]["packages"], precision=meta["precision"],
                            xla_mat_mul_precision=meta.get("xla_mat_mul_precision"))
            if common is None:
                common, split_hash = protocol, meta["split_sha256"]
            if protocol != common or meta["split_sha256"] != split_hash:
                raise ValueError("Standalone runs differ in protocol, environment or data split")
            _, record = selected_checkpoint(Path(path) / "best.pt", split_hash)
            record["metadata_sha256"] = sha256((Path(path) / "metadata.json").read_bytes()).hexdigest()
            candidates.append(record)
        if seen != values:
            raise ValueError(f"Complete both {method} settings before selection")
    winners = {}
    for method, (field, _) in expected.items():
        group = [record for record in candidates if record["training_config"]["method"] == method]
        winners[method] = sorted(group, key=lambda r: (-r["best_val_accuracy"], r["training_config"][field]))[0]
    config = dict(winners["rotation"]["training_config"])
    config.update(name="cutout_rotation_s42", method="cutout_rotation",
                  cutout_length=winners["cutout"]["training_config"]["cutout_length"], download=False)
    # Paths from the rotation run remain useful on the same Colab Drive.
    output = Path(output)
    evidence = output.with_suffix(".selection.json")
    if output.exists() or evidence.exists():
        raise FileExistsError("Choose a new output path; selection records are not overwritten")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, config)
    write_json(evidence, {"created_utc": utc_now(), "selection_metric": "best_full_validation_accuracy",
                          "tie_break": "smaller hyperparameter", "official_test_used": False,
                          "split_sha256": split_hash, "candidates": candidates,
                          "selected": {method: record["checkpoint"] for method, record in winners.items()},
                          "config_sha256": sha256(output.read_bytes()).hexdigest()})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotation-run", type=Path, nargs=2, required=True)
    parser.add_argument("--cutout-run", type=Path, nargs=2, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(f"Selected combination config: {select(args.rotation_run, args.cutout_run, args.output)}")


if __name__ == "__main__":
    main()
