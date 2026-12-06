# Kaixiang: Rotation, Cutout + Rotation and FGSM

Based on `colab_run` commit `70d6075`. Local implementation is on
`kaixiang/rotation-fgsm`. Formal results must come from completed experiments;
CPU pilots and synthetic checks are not final accuracy or robustness results.

## Completed results (updated 2026-12-06)

Both Rotation settings and Cutout + Rotation completed 160 epochs. The selected
Rotation and combination checkpoints have been downloaded and independently
verified, together with seven teammate checkpoints. All nine reproduced their
saved validation accuracies on all 5,000 validation images.

The six-model, full-test FGSM evaluation is complete on CPU/PyTorch 2.11;
training used TPU/PyTorch-XLA 2.9. Use the [FGSM report](../results/fgsm_cpu_s42/README.md)
for the executed notebook, CSV, curves, source snapshot and reproduction commands.
The [combination records](../results/cutout_rotation/README.md) include 160-epoch
histories and training curves. These CPU results can be reported with the actual
environment. The subsequent [full TPU 2.9 evaluation](../results/fgsm_tpu29_s42/README.md)
is also complete, with saved outputs and a CPU/TPU comparison. Clean accuracy
matches; FGSM differences reach 2.19 percentage points. Use one complete,
explicitly labeled evaluation table and curve in the report.

The [completed TPU notebook](../notebooks/Kaixiang_FGSM_TPU29_Completed.ipynb)
now contains the user's full Run all record, including setup output, the result
table and embedded curve. All eight code cells executed without error outputs.
The full-test stage reused the six completed evaluations; no retraining or
independent repeat is implied. The runnable notebook remains a separate file.

Kaixiang's Rotation, Cutout + Rotation and FGSM records are available. The team
still needs to assemble the corruption evaluation results and final report and
poster; this handoff does not establish that those deliverables are complete.

The setup and selection instructions below document the earlier workflow.
The original Cutout selection was initially taken from team documentation and
was subsequently confirmed from the actual completed runs. Historical records
retain that distinction. No test result was used to select hyperparameters.

## What is implemented

- Existing shared ResNet-20 and four-angle rotation objective are reused.
- `configs/rotation_w01.json` and `rotation_w05.json`: formal 160-epoch runs,
  weights 0.1/0.5, batch 128, seed 42, split seed 661.
- `configs/cutout_rotation.json`: intentionally invalid, unselected template.
  Generate a selected configuration with `ece661.select_rotation` below.
- Separate synthetic and real-data pilot configurations are provided for both
  methods. Pilot combination parameters (8, 0.1) are functional-check settings.
- `ece661.pilot` also compares classification-only FGSM input gradients on CPU
  and the selected backend, including models with a rotation head.
- `ece661.fgsm`: each model's own white-box, untargeted classification gradient;
  epsilon 0, 1/255, 2/255, 4/255, 8/255; FP32 raw pixels, model-internal
  normalization, clipping, masked final batches, checkpoint/data hashes,
  JSON/CSV output and reuse of completed model evaluations.
- `ece661.plots`: PNG/SVG learning and FGSM curves, explicitly labeling pilots.

## Local checks (PowerShell)

Use Python 3.11/3.12. On this machine the Anaconda-based `.venv` encountered a
`c10.dll` initialization error, so verification uses a separate `.venv-check`
with bundled CPython 3.12. Do not install these dependencies into Anaconda base.

```powershell
.\.venv-check\Scripts\python.exe -m unittest discover -s tests -v
.\.venv-check\Scripts\python.exe -m ece661.train --config configs/smoke_rotation_cpu.json
.\.venv-check\Scripts\python.exe -m ece661.train --config configs/smoke_cutout_rotation_cpu.json
.\.venv-check\Scripts\python.exe -m ece661.pilot --backend cpu --output artifacts/kaixiang_cpu_compatibility.json
.\.venv-check\Scripts\python.exe -m ece661.train --config configs/pilot_rotation_cpu_real.json --download
.\.venv-check\Scripts\python.exe -m ece661.train --config configs/pilot_cutout_rotation_cpu_real.json --download
```

Use fresh `--name`/`--output` values when repeating. Real-data pilots train only
five batches per epoch but validate on all 5,000 validation images. Formal
configuration files have neither batch limits nor synthetic data. Never promote
a pilot to a formal run using `--resume`.

## Colab preparation

Use `notebooks/Kaixiang_Rotation_Experiments.ipynb` with the archived source ZIP
in `results/rotation/ece661-kaixiang-source.zip`. Copy that ZIP to
`MyDrive/ECE661-Colab/ece661-kaixiang-source.zip`. The notebook uses the team's Colab v5e-1/XLA route, not the
original course-v6e proposal environment. Record the actual environment in the
final report. Select the same runtime and dependencies as the other team runs;
verify actual versions rather than assuming a runtime label guarantees them.

On 2026-12-01, the user's actual `latest` TPU runtime had Python 3.13.18,
torch 2.14.1+cpu, torchvision 0.29.1+cpu and no torch-xla. The companion
notebook therefore runs `scripts/setup_colab_xla.py`, creating an isolated
`/content/ece661-xla-venv` with the repository's `requirements-xla.txt`.
Installation and `pip check` passed on the actual runtime, yielding Python
3.12.15, torch 2.9.0+cpu, torchvision 0.24.0+cpu, torch-xla 2.9.0,
libtpu 0.0.21, NumPy 2.3.3 and Pillow 11.3.0. This does not change the notebook
kernel's Python. Use `/content/ece661-xla-venv/bin/python` for all project
commands. Installation alone does not establish TPU gradient compatibility.
Before combining with teammates' runs, compare their actual metadata packages;
a runtime label or documentation claim is insufficient evidence of a match.

Upload `ece661-kaixiang-source.zip` to `MyDrive/ECE661-Colab/`. Mount Drive and
extract the ZIP to `/content/ece661-project`. The archive already contains the
modified source; `git archive` of the old base commit would omit these changes.

Run the compatibility pilot, then a rotation timing pilot with complete epochs.
The previous team document records failed old-device gradient checks. Require
the updated real-TPU report to pass before formal runs and FGSM. CPU success does
not establish TPU compatibility. Record actual runtime and platform usage.

The updated pilot has now passed on the user's actual v5e-1 session using the
isolated XLA environment: see `results/pilots/kaixiang_colab_xla_compatibility.json`.
Classification FGSM relative gradient errors were 0.752% (baseline) and 0.761%
(rotation), both below 2%; RNG round-trip also passed. Re-run this hardware check
after changing hardware or the numerical stack. A three-step synthetic timing
includes compilation and must not be used to extrapolate full training time.

All files persist under `/content/drive/MyDrive/ECE661-Colab`; this must be your
actual mounted/shared location. Ask teammates for their complete run directories
(not just `best.pt`), the split NPZ and environment/compatibility reports. The
repository alone does not contain these artifacts.

```bash
export PJRT_DEVICE=TPU
ROOT=/content/drive/MyDrive/ECE661-Colab
python -m ece661.pilot --backend xla --tpu-mount /content/drive \
  --output "$ROOT/pilots/kaixiang_compatibility.json"

# Timing pilot: complete epochs, distinct name, never used for selection.
python -m ece661.train --config configs/rotation_w01.json \
  --backend xla --tpu-mount /content/drive --epochs 3 \
  --data-root "$ROOT/data" --split-path "$ROOT/splits/cifar10_s661.npz" \
  --output-root "$ROOT/runs" --name rotation_w01_timing_s42 --download

# Formal standalone runs (160 epochs from the start).
for WEIGHT in 01 05; do
  python -u -m ece661.train --config "configs/rotation_w${WEIGHT}.json" \
    --backend xla --tpu-mount /content/drive \
    --data-root "$ROOT/data" --split-path "$ROOT/splits/cifar10_s661.npz" \
    --output-root "$ROOT/runs" --name "rotation_w${WEIGHT}_colab_s42" --download
done
```

Use the exact same source ZIP for each resumed run: the shared trainer hashes
all package source and configs. Regenerating a config under `configs/` can alter
resume hashes even for another method. Generate selection output under Drive's
`selections/` directory instead. To resume, repeat the original command and add
`--resume`. Do not run two processes writing to the same run directory.

## Validation selection and combination

The selector requires both rotation settings and both Cutout settings, completed
160-epoch metadata, all epoch metrics, best checkpoints and the same protocol,
split and core package versions. It uses clean validation accuracy only; ties
prefer the smaller hyperparameter. It saves the evidence beside the new config.

```bash
python -m ece661.select_rotation \
  --rotation-run "$ROOT/runs/rotation_w01_colab_s42" "$ROOT/runs/rotation_w05_colab_s42" \
  --cutout-run "$ROOT/runs/cutout8_colab_s42" "$ROOT/runs/cutout16_colab_s42" \
  --output "$ROOT/selections/cutout_rotation.json"

python -u -m ece661.train --config "$ROOT/selections/cutout_rotation.json" \
  --backend xla --tpu-mount /content/drive \
  --data-root "$ROOT/data" --split-path "$ROOT/splits/cifar10_s661.npz" \
  --output-root "$ROOT/runs" --name cutout_rotation_colab_s42 --download
```

This is a fresh training run; it does not fine-tune a standalone checkpoint.
The selection JSON's `selected.rotation` identifies the rotation checkpoint to
use in final evaluation. Do not assume weight 0.1 or 0.5 wins.

## FGSM and figures

First test the evaluator on validation. A local CPU pilot example:

```powershell
.\.venv-check\Scripts\python.exe -m ece661.fgsm --backend cpu --split validation --allow-pilot --max-samples 128 --data-root data --split-path data/splits/cifar10_s661.npz --checkpoint runs/rotation_cpu_real_s42/best.pt runs/cutout_rotation_cpu_real_s42/best.pt --output-dir artifacts/fgsm_cpu_pilot
.\.venv-check\Scripts\python.exe -m ece661.plots fgsm --report artifacts/fgsm_cpu_pilot/report.json --output artifacts/fgsm_cpu_pilot/curve
```

Install `matplotlib>=3.9,<4` if the environment lacks it; Colab normally includes
matplotlib. Plotting is separate from training and records no invented values.

For final evaluation, supply six validation-selected checkpoints. The checkpoint
directories must include `config.json`, `metadata.json` and `metrics.jsonl` so
the evaluator can verify formal completion before opening test data. Using
`best.pt` from an intermediate epoch is normal when its run completed 160 epochs.

```bash
# ROTATION_CHECKPOINT comes from the selection evidence; replace other paths if
# teammates' validation selections differ from the current branch documentation.
python -m ece661.fgsm --backend xla --tpu-mount /content/drive --split test \
  --data-root "$ROOT/data" --split-path "$ROOT/splits/cifar10_s661.npz" \
  --checkpoint "$ROOT/runs/baseline_colab_s42/best.pt" \
    "$ROOT/runs/cutout16_colab_s42/best.pt" \
    "$ROOT/runs/mixup_alpha10_colab_s42/best.pt" \
    "$ROOT/runs/cutout16_mixup_alpha10_colab_s42/best.pt" \
    "$ROTATION_CHECKPOINT" "$ROOT/runs/cutout_rotation_colab_s42/best.pt" \
  --output-dir "$ROOT/evaluations/fgsm_test_s42"

python -m ece661.plots fgsm --report "$ROOT/evaluations/fgsm_test_s42/report.json" \
  --output "$ROOT/evaluations/fgsm_test_s42/curve"
python -m ece661.plots training \
  --run "$ROOT/runs/rotation_w01_colab_s42" "$ROOT/runs/rotation_w05_colab_s42" \
        "$ROOT/runs/cutout_rotation_colab_s42" \
  --output "$ROOT/evaluations/rotation_learning_curves"
```

Final evaluation never uses training augmentation or the rotation loss. Accuracy
counts all 10,000 images, not just initially correct ones. Conditional attack
success on clean-correct images is an additional explicitly named metric. The
epsilon-zero row is clean accuracy. Only claim robustness to the tested FGSM
attack. Test results must not be used to choose hyperparameters.

To append missing models, rerun with the same output directory/protocol and their
checkpoints; complete existing models are reused. A different checkpoint for an
already recorded method requires a new output directory. After interruption,
check that the old process has stopped before removing a leftover lock.

## Handoff to teammates and report

Give Chaofan the selected Rotation and Cutout + Rotation run directories for
corruption evaluation. The current `evaluate_corruptions.py` is validation-only;
the team's final 10,000-image corrupted-test evaluation is still a separate task.

Give the group: the two-weight validation comparison, selected checkpoints,
learning curves, all 30 FGSM rows (six methods x five epsilons), gradient check
report, actual training time and your methods/results discussion. Report
single-seed results as single-seed; extra seeds depend on remaining budget.

Explain the shared backbone/two heads, CE plus weighted mean rotation loss,
inference without the auxiliary head, regularization versus robustness, and
the extra four rotation passes in training cost. Final AI disclosure should
reflect the actual implementation, debugging and documentation assistance.

## Standard Rotation experiment notebook

Use `notebooks/Kaixiang_Rotation_Experiments.ipynb` for the two Rotation runs.
`RUN_MODE='auto'` starts missing runs, resumes checkpoints and reuses completed
runs. `retrain` requires a new `RUN_TAG`; `results` only reads saved histories.
Training stdout is appended to the run log. Final tables and learning curves
read every epoch from `metrics.jsonl`, including epochs before a restart.
Resume provenance remains in `attempts.jsonl`; prior metadata is archived.
Only recover a stale lock after the old runtime has ended. The current notebook
enables this for the already-confirmed terminated session.

The notebook is separate from the frozen source ZIP and does not alter training
code or dependencies. It exports `summary.csv`, `epoch_metrics.csv`, `report.json`
and `learning_curves.png/.svg` under `evaluations/rotation<optional_tag>/`.
It has passed local workflow and real-log reporting checks. Plotting subprocesses
explicitly use `MPLBACKEND=Agg`, since Colab's inherited inline backend is not
available in the isolated training environment.

Both Rotation runs completed 160 epochs on 2026-12-02. The executed notebook,
summary and extracted learning curves are included in `results/rotation/` and
`notebooks/Kaixiang_Rotation_Experiments_Completed.ipynb`. Weight 0.5 was selected
from validation accuracy (90.98%, versus 90.78% for weight 0.1). The later formal
Cutout + Rotation and official-test FGSM results are linked at the top of this document.
