"""Build the paper's validation history and six-model TPU FGSM figure."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
STYLES = {
    "baseline": ("Baseline", "#50575D", "o", "-"),
    "cutout": ("Cutout-16", "#0072B2", "^", "--"),
    "mixup": ("Mixup", "#007A5D", "s", "-"),
    "cutout_mixup": ("Cutout + Mixup", "#A95D00", "D", "-."),
    "rotation": ("Rotation", "#694C9C", "v", "-"),
    "cutout_rotation": ("Cutout + Rotation", "#C34250", "x", "--"),
}
TRAINING_RUNS = {
    "rotation": "rotation_w05_colab_s42",
    "cutout_rotation": "cutout16_rotation_w05_colab_s42",
}
EPSILONS = (0, 1, 2, 4, 8)


def main():
    plt.rcParams.update({"font.size": 7.2, "pdf.fonttype": 42, "axes.linewidth": 0.6})
    fig, (learning, attack) = plt.subplots(1, 2, figsize=(5.5, 2.42))
    fig.subplots_adjust(left=0.082, right=0.986, top=0.88, bottom=0.36, wspace=0.30)
    for ax in (learning, attack):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2.6, width=0.55, pad=2)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE0E2", linewidth=0.5)

    for method, run in TRAINING_RUNS.items():
        path = RESULTS / "cutout_rotation" / "runs" / run / "metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        epochs = [row["epoch"] for row in rows]
        if epochs != list(range(1, 161)) or any(row["validation"]["samples"] != 5000 for row in rows):
            raise ValueError(f"Incomplete validation history for {run}")
        _, color, _, linestyle = STYLES[method]
        learning.plot(epochs, [100 * row["validation"]["accuracy"] for row in rows],
                      color=color, linestyle=linestyle, linewidth=0.95)
    for epoch in (80, 120):
        learning.axvline(epoch, color="#99A3A6", linestyle=":", linewidth=0.6, zorder=0)
    learning.set(xlim=(1, 160), xticks=[1, 40, 80, 120, 160], xlabel="Training epoch",
                 ylim=(30, 100), yticks=[40, 60, 80, 100])
    learning.set_title("(a)  Validation accuracy (%)", loc="left", size=8.3, pad=5)

    with (RESULTS / "fgsm_tpu29_s42" / "conditions.csv").open(newline="") as stream:
        attack_rows = list(csv.DictReader(stream))
    if len(attack_rows) != len(STYLES) * len(EPSILONS):
        raise ValueError("Expected six FGSM methods at five budgets")
    for method, (name, color, marker, linestyle) in STYLES.items():
        rows = sorted((row for row in attack_rows if row["method"] == method),
                      key=lambda row: float(row["epsilon_255"]))
        if tuple(float(row["epsilon_255"]) for row in rows) != EPSILONS:
            raise ValueError(f"Unexpected FGSM conditions for {method}")
        if any(row["split"] != "cifar10_test" or int(row["samples"]) != 10000 for row in rows):
            raise ValueError(f"Incomplete test results for {method}")
        attack.plot(EPSILONS, [100 * float(row["accuracy"]) for row in rows], label=name,
                    color=color, marker=marker, linestyle=linestyle, linewidth=1.05,
                    markersize=3.0, markeredgewidth=0.7)
    attack.set(xlim=(-0.23, 8.23), xticks=EPSILONS, xlabel="Pixel perturbation budget (255ε)",
               ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    attack.set_title("(b)  FGSM test accuracy (%)", loc="left", size=8.3, pad=5)
    handles, labels = attack.get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               columnspacing=1.55, handlelength=2.0, handletextpad=0.55, frameon=False)

    output = ROOT / "Report" / "figures" / "training_and_fgsm.pdf"
    preview = ROOT / "artifacts" / "paper_qa" / "training_and_fgsm.png"
    for path in (output, preview):
        path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Title": "Validation learning curves and TPU FGSM test accuracy"})
    fig.savefig(preview, dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    main()
