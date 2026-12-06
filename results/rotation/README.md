# Rotation results

ResNet-20 on CIFAR-10, seed 42, split seed 661, 45,000 training and 5,000
validation images, 160 epochs, batch size 128. Each training epoch processes
44,928 images with `drop_last=True`; validation includes all 5,000 images.

| Rotation weight | Epochs | Best validation accuracy | Best epoch | Last validation accuracy |
|---|---:|---:|---:|---:|
| 0.1 | 160 | 90.78% | 119 | 90.50% |
| 0.5 | 160 | **90.98%** | 89 | 90.78% |

Weight **0.5** is selected by validation accuracy. Its advantage is 0.20
percentage points in this single-seed comparison. This is not a test-set result
or a claim of statistical significance.

![Rotation learning curves](learning_curves.png)

## Evidence

- [Completed notebook](../../notebooks/Kaixiang_Rotation_Experiments_Completed.ipynb):
  saved execution outputs, summary and embedded learning curves. The reporting
  cell read 320 epoch records from the two runs and validated their completion
  records and selected checkpoints before plotting.
- `summary.json` and `summary.csv`: values transcribed from that notebook's
  output table, with the input notebook's SHA-256 for traceability.
- `learning_curves.png`: the original PNG extracted from the notebook output.
- `ece661-kaixiang-source.zip`: the exact source-only archive used for training,
  SHA-256 `dcb7c63ae20e5883531ad6a9bbaa343ef1edb11eea07cd496fa2455a7877c5b6`.
  This historical archive is retained for checkpoint compatibility; use the
  current experiment notebook linked below as the execution interface.

The weight-0.5 run resumed after epoch 37. The plots include the full 1–160 epoch
histories. Detailed resume provenance is retained in the Drive run directories.
The exported notebook was checked locally. The selected weight-0.5 checkpoint
and its complete 160-epoch records were subsequently downloaded and validated;
the weight-0.1 sweep evidence remains the original executed notebook. See the
[later validation audit](../fgsm_cpu_s42/validation_audit.json).

## Reproduction and model handoff

Use [Rotation experiments](../../notebooks/Kaixiang_Rotation_Experiments.ipynb).
Copy the archived ZIP into `MyDrive/ECE661-Colab/ece661-kaixiang-source.zip`.
`RUN_MODE='auto'` resumes existing runs; `retrain` requires a new `RUN_TAG`.
`results` reads saved histories without training. Training uses Colab v5e-1 and
the isolated XLA environment prepared by `scripts/setup_colab_xla.py`.
Use the exact archived ZIP when resuming these checkpoints: Git can normalize
line endings, which changes the byte hashes checked by the resume guard.

Full artifacts remain in the training account's Google Drive:

```text
ECE661-Colab/
  runs/rotation_w01_colab_s42/
  runs/rotation_w05_colab_s42/
  splits/cifar10_s661.npz
  environments/
  evaluations/rotation/
```

Each run directory contains `best.pt`, `last.pt`, `config.json`, `metadata.json`,
`metrics.jsonl`, `attempts.jsonl`, `split.npz` and its source snapshot. Share these
directories through the team's Drive access; no account-specific sharing link
is included in this repository yet. A notebook alone does not contain models.

The [formal Cutout + Rotation run](../cutout_rotation/README.md) and
[six-model official-test FGSM evaluation](../fgsm_cpu_s42/README.md) are now
complete. The latter used a shared CPU/PyTorch 2.11 evaluation environment.
The original `summary.json` is the dated Rotation-sweep snapshot; its outstanding
items and download status describe that earlier checkpoint, not current status.
