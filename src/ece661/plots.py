"""Export learning curves and FGSM curves using matplotlib (no fabricated data)."""

import argparse
import json
from pathlib import Path


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save(figure, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=200, bbox_inches="tight")
    figure.savefig(output.with_suffix(".svg"), bbox_inches="tight")


def fgsm_plot(report_path, output):
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    plt = pyplot()
    fig, axis = plt.subplots(figsize=(7.5, 4.5))
    for method, model in report["models"].items():
        rows = sorted(model["conditions"], key=lambda row: row["epsilon"])
        label = f"{method.replace('_', ' + ')} (seed {model['training_config']['seed']})"
        axis.plot([row["epsilon_255"] for row in rows], [100 * row["accuracy"] for row in rows],
                  marker="o", label=label)
    prefix = "PILOT - " if report["protocol"]["pilot"] else ""
    axis.set(title=f"{prefix}FGSM on {report['protocol']['dataset']}",
             xlabel="Perturbation budget (epsilon x 255)", ylabel="Accuracy (%)", ylim=(0, 100))
    axis.set_xticks([0, 1, 2, 4, 8])
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    fig.text(0.5, -0.02, "Single-seed curves; white-box single-step FGSM; all samples counted.", ha="center", fontsize=8)
    save(fig, output)
    plt.close(fig)


def training_plot(run_paths, output):
    plt = pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    pilot = False
    for run_path in run_paths:
        root = Path(run_path)
        rows = [json.loads(line) for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        pilot = pilot or meta["pilot"]
        label = f"{config['method']} w={config['rotation_weight']:g}, seed={config['seed']}"
        epochs = [row["epoch"] for row in rows]
        for axis, values in zip(axes, ([100 * row["validation"]["accuracy"] for row in rows],
                                      [row["train"]["classification_loss"] for row in rows],
                                      [row["train"]["auxiliary_loss"] for row in rows])):
            axis.plot(epochs, values, label=label, marker="o" if len(rows) < 5 else None)
    for axis, title in zip(axes, ("Validation accuracy (%)", "Training classification loss", "Training rotation loss (unweighted)")):
        axis.set(xlabel="Epoch", title=title)
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.suptitle(("PILOT - " if pilot else "") + "Rotation training curves")
    fig.tight_layout()
    save(fig, output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="kind", required=True)
    fgsm = commands.add_parser("fgsm")
    fgsm.add_argument("--report", type=Path, required=True)
    fgsm.add_argument("--output", type=Path, required=True)
    training = commands.add_parser("training")
    training.add_argument("--run", type=Path, nargs="+", required=True)
    training.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.kind == "fgsm":
        fgsm_plot(args.report, args.output)
    else:
        training_plot(args.run, args.output)


if __name__ == "__main__":
    main()
