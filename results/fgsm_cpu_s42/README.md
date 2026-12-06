# Six-model FGSM results

Completed evaluation on all 10,000 CIFAR-10 test images, training seed 42 and
split seed 661. All six selected models use the same CPU evaluation environment:
Python 3.12.16, PyTorch 2.11.0+cpu, torchvision 0.26.0+cpu, NumPy 2.3.3 and
Pillow 11.3.0. The models were trained on Colab TPU with PyTorch/XLA 2.9.
CPU evaluation timings are not TPU training timings.

| Method | Clean | 1/255 | 2/255 | 4/255 | 8/255 |
|---|---:|---:|---:|---:|---:|
| baseline | 90.79% | 40.38% | 25.63% | 18.70% | 15.63% |
| cutout | 92.51% | 41.76% | 24.29% | 17.50% | 14.05% |
| cutout_mixup | 90.97% | 54.16% | 43.26% | 35.91% | 25.30% |
| cutout_rotation | 91.14% | 43.65% | 25.69% | 16.12% | 12.11% |
| mixup | 91.69% | 55.76% | 45.88% | 39.83% | 32.54% |
| rotation | 90.23% | 41.00% | 23.39% | 15.77% | 12.37% |

![FGSM accuracy](fgsm_curve.png)

Each model generates its own white-box, untargeted FGSM examples using the
true-label classification loss and evaluation-mode BatchNorm. Input gradients
are float32; attacks operate in raw [0,1] pixels and are clipped to [0,1]. The
rotation head is removed for evaluation. Accuracy includes initially incorrect
images. Hyperparameters and checkpoints were selected on validation data before
testing. These are single-seed, single-step FGSM results, not a claim of general
adversarial robustness. Mixup has the highest measured accuracy at every
nonzero epsilon here; neither combination improves over standalone Mixup.

## Files

- `report.json`: original evaluation report, counts, bounds, hashes, environment
  and timings. Absolute paths record the original host and are not portable.
- `conditions.csv`: 30 rows, six methods and five epsilon values.
- `fgsm_curve.png` / `.svg`: exported plot.
- `selection.json`: validation choices and selected run names.
- `validation_audit.json` / `MODEL_CHECK.txt`: all nine downloaded checkpoints
  passed full 5,000-image validation reproduction and 16-image FGSM checks.
  Original and retrained Cutout16 best model tensors were identical; the retrain
  is the copy evaluated here. The audit does not include the weight-0.1 Rotation
  checkpoint, whose sweep evidence is in the earlier completed notebook.
- `training_runs.json`: training environments, summed training/validation epoch
  seconds and the last trainer invocation duration. After a resume, the last
  session duration is not total training time. Epoch sums exclude session setup
  and checkpoint overhead.
- `code/`: exact evaluation source snapshot, preserved without rewriting.
- [Executed notebook](../../notebooks/Kaixiang_FGSM_Completed.ipynb): original
  executed code, printed table and embedded curve. Its cells use the original
  delivery folder layout; use the repository commands below to reproduce.

## Reproduction

Use Python 3.12 and install from the repository root:

```bash
python -m pip install -r requirements-cpu.txt -r requirements-plots.txt -e .
```

Obtain the selected run directories from the team's shared Drive. Keep each
`best.pt`, `metadata.json`, `config.json`, `metrics.jsonl` and the shared split.
Set `RUNS_ROOT`, `SPLIT_PATH` and `DATA_ROOT` to the local artifact locations.
The data directory must contain the official CIFAR-10 Python data files.
Checkpoints, the dataset and the split archive are kept outside Git. The split
SHA-256 must be
`ce04d3df9d0187afbf3b3a2294fb6074fcf5040efc996c0161b61e71f325cecd`.
From the repository root, run this in a Bash shell:

```bash
export MPLBACKEND=Agg
python -m ece661.fgsm --backend cpu --split test \
  --data-root "$DATA_ROOT" --split-path "$SPLIT_PATH" \
  --checkpoint "$RUNS_ROOT/baseline_colab_s42/best.pt" \
    "$RUNS_ROOT/cutout16_colab_s42_retrain_numpy233/best.pt" \
    "$RUNS_ROOT/mixup_alpha10_colab_s42/best.pt" \
    "$RUNS_ROOT/cutout16_mixup_alpha10_colab_s42/best.pt" \
    "$RUNS_ROOT/rotation_w05_colab_s42/best.pt" \
    "$RUNS_ROOT/cutout16_rotation_w05_colab_s42/best.pt" \
  --output-dir artifacts/fgsm_cpu_reproduction
python -m ece661.plots fgsm \
  --report artifacts/fgsm_cpu_reproduction/report.json \
  --output artifacts/fgsm_cpu_reproduction/fgsm_curve
```

The [optional TPU notebook](../../notebooks/Kaixiang_FGSM_TPU29.ipynb) restores
PyTorch/XLA 2.9 and can compare these results against TPU evaluation. It has not
been executed on TPU. Local checks covered syntax, input hashes and the trained
gradient-check program using CPU substitution, not CPU/TPU equivalence.
TPU re-evaluation is not required to report these CPU results; state the actual
evaluation environment. No models need to be retrained for this evaluation.

For optional TPU evaluation, `ROOT` is the mounted training input directory.
The notebook saves downloaded inputs, new results and the export under the
runtime account's own `MyDrive/ECE661-FGSM`, outside the shared training folder.
A shortcut visible in the Drive web UI does not establish write access through
the Colab mount. The gradient subprocess checks output-directory creation and
file writing before starting TPU computation. Results are in
`ECE661-FGSM/fgsm_test_xla29_s42`; the ZIP is in `ECE661-FGSM/handoff`.
