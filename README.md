# Regularization and Robustness of ResNet-20 on CIFAR-10


This ECE 661 project compares a ResNet-20 baseline with Cutout, Mixup, an auxiliary rotation-prediction task, and two combinations. We trained nine configurations and used validation accuracy for model selection. We compared six checkpoints on the official CIFAR-10 test set using clean images, five corruption types at five severity levels, and single-step FGSM (Fast Gradient Sign Method).

## Experiment notebooks

The Colab workflows include environment setup, experiment settings, and execution cells in [`notebooks/`](notebooks/).

| Workflow | Notebook |
| --- | --- |
| Baseline, Cutout, Mixup, and Cutout + Mixup training, with a four-model corruption evaluation | [Main Colab notebook](notebooks/ECE661_project_colab_run.ipynb) |
| Rotation and Cutout + Rotation training | [Rotation](notebooks/Kaixiang_Rotation_Experiments.ipynb) and [Cutout + Rotation](notebooks/Kaixiang_Cutout_Rotation.ipynb) |
| Single-step FGSM evaluation on TPU | [FGSM](notebooks/Kaixiang_FGSM_TPU29.ipynb) |

## Regenerate the corruption severity analysis

Run these commands from the repository root.

```bash
python -m pip install -r requirements-plots.txt
python scripts/analyze_corruption_severity.py
```

The script uses the saved clean and corruption results for all six models to regenerate per-severity rankings, accuracy drops from clean test performance, and plots. The output goes to [`results/corruption_test_s42/severity/`](results/corruption_test_s42/severity/).

## Experiment directories

| Directory | Contents |
| --- | --- |
| [`src/ece661/`](src/ece661/) | ResNet-20, CIFAR-10 data handling, training objectives, and shared training and evaluation code. |
| [`configs/`](configs/) | JSON settings for the training and pilot experiments. |
| [`scripts/`](scripts/) | Environment setup, evaluation, and plotting utilities. |
| [`results/`](results/) | Training summaries, clean and corrupted test results, FGSM measurements, and generated figures. |
| [`tests/`](tests/) | Automated checks for the model, data, training, and evaluation code. |
