"""Compute exact severity ranks and own-clean accuracy drops from saved evaluation results."""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


MODELS = {
    "baseline": "Baseline", "cutout": "Cutout-16", "mixup": "Mixup",
    "cutout_mixup": "Cutout + Mixup", "rotation": "Rotation",
    "cutout_rotation": "Cutout + Rotation",
}
KINDS = ("gaussian_noise", "shot_noise", "impulse_noise", "brightness", "contrast")
LEVELS = range(1, 6)
N_TEST = 10_000
INK = "#17353b"
MUTED = "#405c60"
RANK_COLORS = ("#11675c", "#b4ddcc", "#cce6dd", "#dfede6", "#ebf3ed", "#f2f5f2")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ranks(values, *, higher):
    """Competition rank of unrounded values. A tie for second yields ranks 1,2,2,4."""
    ordered = sorted(values.values(), reverse=higher)
    return {method: ordered.index(value) + 1 for method, value in values.items()}


def load_scores(source):
    report = json.loads((source / "report.json").read_text(encoding="utf-8"))
    protocol = report["protocol"]
    if protocol["dataset"] != "cifar10_test" or not protocol["official_test_used"] or protocol["samples"] != N_TEST:
        raise ValueError("Expected the official 10,000-image CIFAR-10 test partition.")
    if set(report["models"]) != set(MODELS):
        raise ValueError("The report is missing selected models or includes unexpected models.")
    seeds = {model["training_config"]["seed"] for model in report["models"].values()}
    if len(seeds) != 1:
        raise ValueError("Expected the same training seed across all six selected models.")
    rows = read_csv(source / "summary.csv")
    if len(rows) != len(MODELS) or {r["method"] for r in rows} != set(MODELS):
        raise ValueError("Expected one summary for each of the six selected models.")
    summary = {r["method"]: {k: Decimal(v) for k, v in r.items() if k != "method"} for r in rows}
    scores = {}
    for r in read_csv(source / "conditions.csv"):
        m, k, s = r["method"], r["corruption"], int(r["severity"])
        n, correct = int(r["samples"]), int(r["correct"])
        if (m, k, s) in scores or n != N_TEST or not 0 <= correct <= n:
            raise ValueError(f"Duplicated condition or unexpected sample counts for {(m, k, s)}.")
        if Decimal(correct) / n != Decimal(r["accuracy"]):
            raise ValueError(f"Accuracy and correct count disagree for {(m, k, s)}.")
        original = report["models"][m]["conditions"][f"{k}_s{s}"]
        if original["correct"] != correct or original["samples"] != n:
            raise ValueError(f"Condition counts differ from report.json for {(m, k, s)}.")
        scores[m, k, s] = correct
    if set(scores) != {(m, k, s) for m in MODELS for k in KINDS for s in LEVELS}:
        raise ValueError("Expected the full six-model, five-corruption, five-severity design.")
    for m, row in summary.items():
        means = {k: Decimal(sum(scores[m, k, s] for s in LEVELS)) / (N_TEST * len(LEVELS)) for k in KINDS}
        if any(row[k] != means[k] for k in KINDS) or row["mean_25"] != sum(means.values()) / len(KINDS):
            raise ValueError(f"Saved summary does not match the condition counts for {m}.")
        clean = report["models"][m]["clean_test"]
        if clean["samples"] != N_TEST or Decimal(clean["correct"]) / N_TEST != row["clean"]:
            raise ValueError(f"Clean accuracy differs from report.json for {m}.")
        if not 0 <= row["clean"] <= 1 or row["clean_minus_mean"] != row["clean"] - row["mean_25"]:
            raise ValueError(f"Inconsistent clean accuracy or aggregate clean drop for {m}.")
    return {m: row["clean"] * 100 for m, row in summary.items()}, scores, seeds.pop()


def analysis(clean, scores):
    detail, summaries, winners = [], [], []
    for s in LEVELS:
        totals = dict.fromkeys(MODELS, 0)
        for k in KINDS:
            acc = {m: Decimal(scores[m, k, s]) * 100 / N_TEST for m in MODELS}
            drop = {m: clean[m] - acc[m] for m in MODELS}
            acc_rank, drop_rank = ranks(acc, higher=True), ranks(drop, higher=False)
            for m in MODELS:
                totals[m] += scores[m, k, s]
                detail.append(dict(method=m, corruption=k, severity=s, correct=scores[m, k, s],
                                   samples=N_TEST, clean_accuracy_pct=f"{clean[m]:.2f}",
                                   accuracy_pct=f"{acc[m]:.2f}", clean_drop_pp=f"{drop[m]:.2f}",
                                   accuracy_rank=acc_rank[m], clean_drop_rank=drop_rank[m]))
            winners.append(dict(severity=s, corruption=k,
                                accuracy_winners="|".join(m for m in MODELS if acc_rank[m] == 1),
                                highest_accuracy_pct=f"{max(acc.values()):.2f}",
                                clean_drop_winners="|".join(m for m in MODELS if drop_rank[m] == 1),
                                smallest_clean_drop_pp=f"{min(drop.values()):.2f}"))
        scored = N_TEST * len(KINDS)
        acc = {m: Decimal(totals[m]) * 100 / scored for m in MODELS}
        drop = {m: clean[m] - acc[m] for m in MODELS}
        acc_rank, drop_rank = ranks(acc, higher=True), ranks(drop, higher=False)
        for m in MODELS:
            summaries.append(dict(method=m, severity=s, corruption_types=len(KINDS),
                                  image_evaluations=scored, total_correct=totals[m],
                                  clean_accuracy_pct=f"{clean[m]:.2f}",
                                  mean_accuracy_pct=f"{acc[m]:.3f}", mean_clean_drop_pp=f"{drop[m]:.3f}",
                                  accuracy_rank=acc_rank[m], clean_drop_rank=drop_rank[m]))
    return detail, summaries, winners


def export(fig, output, stem):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(output / f"{stem}.{ext}", dpi=320, facecolor="white")
    plt.close(fig)


def rank_figure(lookup, seed, output):
    fig = plt.figure(figsize=(8.4, 4.15))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 8.4), ylim=(0, 4.15))
    ax.axis("off")
    ax.text(.13, 3.83, "Accuracy rank by corruption severity", color=INK, fontsize=17, weight="bold")
    ax.text(.13, 3.56, "Each cell shows the rank and mean test accuracy across five corruption types.",
            color=MUTED, fontsize=9.5)
    x0, y0, dx, dy = 2.04, 3.12, 1.24, .443
    ax.text(.13, 3.21, "Training method", color=INK, weight="bold", fontsize=9.3)
    for i, s in enumerate(LEVELS):
        ax.text(x0+(i+.5)*dx, 3.21, f"Severity {s}", color=INK, weight="bold", fontsize=9.3, ha="center")
    ordinal = ("1st", "2nd", "3rd", "4th", "5th", "6th")
    for j, (m, label) in enumerate(MODELS.items()):
        y = y0 - (j+1)*dy
        ax.text(.13, y+.5*dy, label, va="center", color=INK, fontsize=10)
        for i, s in enumerate(LEVELS):
            row = lookup[m, s]
            rank = row["accuracy_rank"]
            x = x0 + i*dx
            ax.add_patch(Rectangle((x+.012, y+.011), dx-.024, dy-.022,
                                   color=RANK_COLORS[rank-1], linewidth=0))
            color = "white" if rank == 1 else INK
            ax.text(x+.5*dx, y+.657*dy, ordinal[rank-1], ha="center", va="center",
                    fontsize=10.8, weight="bold", color=color)
            ax.text(x+.5*dx, y+.286*dy, row["mean_accuracy_pct"]+"%", ha="center", va="center",
                    fontsize=8.6, color=color)
    ax.text(.13, .11, f"Rank 1 is highest. Each condition uses the same 10,000 CIFAR-10 test images. Training seed {seed}.",
            color=MUTED, fontsize=8.7)
    export(fig, output, "accuracy_rank_by_severity")


def drop_figure(lookup, seed, output):
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 4.35), sharey=True)
    fig.subplots_adjust(left=.068, right=.982, top=.765, bottom=.16, wspace=.16, hspace=.64)
    fig.text(.015, .923, "Accuracy loss from each model’s clean baseline", color=INK, fontsize=17, weight="bold")
    fig.text(.015, .86, "Drop in percentage points = clean accuracy − mean accuracy across five corruption types.",
             color=MUTED, fontsize=9.5)
    for ax, (m, name) in zip(axes.flat, MODELS.items()):
        drop = [float(lookup[m, s]["mean_clean_drop_pp"]) for s in LEVELS]
        best = [lookup[m, s]["clean_drop_rank"] == 1 for s in LEVELS]
        ax.set_title(name, loc="left", color=INK, fontsize=10.5, weight="bold", pad=2.2)
        ax.set(xlim=(.55, 5.45), ylim=(18, 79), xticks=list(LEVELS), yticks=[20, 40, 60])
        ax.grid(axis="y", color="#d6e1dc", linewidth=.55)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#bccdc4")
        ax.tick_params(length=0, pad=2.5, labelsize=8, colors=MUTED)
        ax.plot(LEVELS, drop, lw=1.6, color="#34796d", zorder=2)
        for s, loss, winner in zip(LEVELS, drop, best):
            ax.plot(s, loss, marker="D" if winner else "o", markersize=4.5 if winner else 3.1,
                    markeredgewidth=0, color="#1b6459", zorder=3)
            ax.annotate(f"{loss:.2f}", (s,loss), xytext=(0,4.2), textcoords="offset points",
                        ha="center", fontsize=7.5, weight="bold" if winner else "normal", color=INK)
    fig.text(.53, .082, "Corruption severity", ha="center", color=INK, fontsize=9)
    fig.text(.015, .02, f"Diamonds mark the smallest drop at each severity. All panels share a vertical scale. Training seed {seed}.",
             color=MUTED, fontsize=8.7)
    export(fig, output, "clean_drop_by_severity")


def main():
    default = Path(__file__).resolve().parents[1] / "results" / "corruption_test_s42"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=default,
                        help="Directory holding conditions.csv, summary.csv and the original report.json")
    parser.add_argument("--output-dir", type=Path, help="Default: severity/ under --results-dir")
    args = parser.parse_args()
    output = args.output_dir or args.results_dir / "severity"
    clean, scores, seed = load_scores(args.results_dir)
    detail, summary, winners = analysis(clean, scores)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "condition_drops.csv", detail)
    write_csv(output / "severity_summary.csv", summary)
    write_csv(output / "condition_winners.csv", winners)
    matplotlib.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42, "svg.fonttype":"path",
                                "svg.hashsalt":"ece661-corruption-severity"})
    lookup = {(r["method"], r["severity"]): r for r in summary}
    rank_figure(lookup, seed, output)
    drop_figure(lookup, seed, output)


if __name__ == "__main__":
    main()
