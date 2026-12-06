# Clean CIFAR-10 hyperparameter comparison

The settings and best-validation epochs were fixed before testing. Each measured checkpoint reproduced its archived accuracy on the 5,000 validation images and was then scored on all 10,000 official test images. The CPU evaluator uses the same image, label and split hashes as the [six-model corruption evaluation](../corruption_test_s42/report.json). The original six checkpoints remain the comparison set for corruptions and FGSM.

| Run | Best epoch | Validation accuracy | Clean test correct / 10,000 | Clean test accuracy |
| --- | ---: | ---: | ---: | ---: |
| Cutout-8 | 140 | 91.86% | — | — |
| [Cutout-16](cutout16_colab_s42_retrain_numpy233.json) | 155 | 93.28% | 9,251 | 92.51% |
| Mixup α = 0.2 | 119 | 91.82% | — | — |
| [Mixup α = 1.0](mixup_alpha10_colab_s42.json) | 136 | 92.12% | 9,169 | 91.69% |
| [Rotation w = 0.1](rotation_w01_colab_s42.json) | 119 | 90.78% | 9,036 | 90.36% |
| [Rotation w = 0.5](rotation_w05_colab_s42.json) | 89 | 90.98% | 9,023 | 90.23% |

The increase from rotation weight 0.1 to 0.5 changed validation accuracy by **+0.20 percentage points** and clean test accuracy by **−0.13 percentage points**. Dashes mark the two unavailable checkpoints. Their run names are `cutout8_colab_s42` and `mixup_alpha02_colab_s42`. Their epochs, validation scores and expected checkpoint hashes are in the [original checkpoint audit](../fgsm_cpu_s42/validation_audit.json).

Run from the repository root in the CPU evaluation environment. Pass one or more paths and preserve each checkpoint's training run directory name.

```bash
python -m scripts.evaluate_clean_ablation \
  --data-root "$DATA_ROOT" --split-path "$SPLIT_PATH" \
  --output-dir results/clean_ablation_s42 \
  --checkpoint "$RUNS_ROOT/rotation_w01_colab_s42/best.pt"
```
