# CIFAR-10 官方测试集损坏评估

六个在验证集上选定的 ResNet-20 模型均已完成评估。每个模型使用相同的 10,000 张官方 CIFAR-10 测试图像，覆盖 5 种损坏、每种 5 档强度，共 150 条模型与条件的准确率记录。下表以百分比表示准确率，各损坏列对五档强度等权平均，最后一列对全部 25 个条件等权平均。粗体表示该列六个模型中的最高值。

| 模型 | 干净测试 | 高斯噪声 | 散粒噪声 | 脉冲噪声 | 亮度 | 对比度 | 25 条件平均 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 90.79% | 19.83% | 19.37% | 28.90% | 83.89% | 43.95% | 39.19% |
| Cutout-16 | **92.51%** | 15.39% | 15.43% | 25.28% | **85.37%** | 45.09% | 37.31% |
| Mixup（α = 1） | 91.69% | **24.49%** | **23.92%** | 30.27% | 85.07% | **56.40%** | **44.03%** |
| Cutout-16 + Mixup（α = 1） | 90.97% | 18.08% | 18.40% | 26.63% | 85.11% | 54.99% | 40.64% |
| Rotation（权重 0.5） | 90.23% | 21.61% | 21.86% | **31.09%** | 83.33% | 43.48% | 40.28% |
| Cutout-16 + Rotation（权重 0.5） | 91.14% | 14.82% | 15.35% | 24.43% | 83.73% | 44.60% | 36.59% |

Cutout-16 的干净准确率比 Baseline 高 1.72 个百分点，但其损坏平均准确率低 1.88 个百分点。Mixup 在高斯噪声、散粒噪声和对比度上平均最好。Rotation 的脉冲噪声平均准确率最高，而且在强度 5 的三种噪声上均排名第一；对应准确率为 13.32%（高斯）、13.36%（散粒）和 14.06%（脉冲）。Rotation 在亮度和对比度上的平均准确率最低。Cutout + Rotation 的三种噪声平均准确率和 25 条件总平均均为六模型最低。

![Accuracy by corruption type and severity](accuracy_by_severity.png)

## Corruption results for the course report

We evaluated six validation-selected ResNet-20 checkpoints on the official CIFAR-10 test set, using a single training seed (42). Each checkpoint saw the same 10,000 images at each of 25 corruption conditions. Cutout-16 achieved the highest clean accuracy (92.51%) and the highest accuracy under brightness changes (85.37% averaged over five severities). Its mean accuracy across all corruptions (37.31%) fell below the baseline (39.19%). Mixup had the highest overall mean (44.03%) and led on Gaussian noise, shot noise, and contrast.

Rotation achieved the highest mean accuracy on impulse noise (31.09%). It also ranked first at the most severe level of all three noise types, although its accuracy at that level ranged from only 13.32% to 14.06%. Adding Cutout to Rotation raised clean accuracy from 90.23% to 91.14% but lowered the 25-condition mean from 40.28% to 36.59%, the lowest of the six models. Rotation and Cutout + Rotation took 68.96 and 66.16 minutes of TPU training and validation, respectively, compared with 43.20 minutes for Mixup. These comparisons describe one training seed.

## 英文海报素材

[英文课程报告](../../Report/regularization_robustness.pdf)对助教提出的两个问题给出了独立的图。固定强度后，五类损坏等权平均，Mixup 在强度 1–3 排名第一，Cutout + Mixup 在强度 4–5 排名第一。以每个模型自身的干净准确率为参照，总体降幅最小的是 Mixup（47.66 个百分点）。强度 5 时，降幅最小的是 Cutout + Mixup（64.56 个百分点）。

- [分强度准确率和排名图](severity/accuracy_rank_by_severity.pdf)及[数值和名次](severity/severity_summary.csv)。
- [从各自干净准确率下降的幅度](severity/clean_drop_by_severity.pdf)、[150 项逐条件明细](severity/condition_drops.csv)及[各类各档的领先模型](severity/condition_winners.csv)。准确率排名和降幅排名均按未四舍五入的值计算，并列时保留相同名次。
- 从仓库根目录运行 `python scripts/analyze_corruption_severity.py`，可以从原始正确数复算上述图表。

[六模型对照表与英文结论](poster/table_and_findings.html)可直接复制到海报。耗时取自[已选检查点对应的训练日志](../fgsm_cpu_s42/training_runs.json)，统计 Colab TPU 上全部 160 轮训练和验证，不计会话启动或保存检查点的开销。[六模型按损坏类型对照的热图（SVG）](poster/corruption_by_type.svg)另有[印刷用 PDF](poster/corruption_by_type.pdf) 和[高清 PNG](poster/corruption_by_type.png)。

## 数据与复现

- [逐条件 CSV](conditions.csv) 包含每个模型、损坏及强度组合的准确率、正确数、样本数和图像哈希。[汇总 CSV](summary.csv) 使用 0–1 比例，`clean_minus_mean` 是干净准确率与 25 条件平均的差。
- [原始评估报告](report.json) 保存环境、输入和模型的 SHA-256、每项指标与计时。损坏评估使用本机 CPU、PyTorch 2.11.0+cpu、float32，损坏种子为 661。测试图像、标签及划分的 SHA-256、六个检查点哈希与各自的干净测试正确数均与[干净测试记录](../fgsm_cpu_s42/report.json)一致。
- [运行命令与模型路径](../../docs/COLAB_SETUP.md#6-官方测试集的六模型损坏评估)。本机权重位于 `artifacts/corruption_inputs/runs/<run_name>/best.pt`。两份新权重来自 Kaixiang 的压缩包，文件哈希亦与[六模型 TPU FGSM 记录](../fgsm_tpu29_s42/report.json)一致。
- 完整工作目录为 `artifacts/corruption_test_s42/`，包含 `images/`、`split.npz` 和评估脚本快照。两次 CPU 评估使用相同的参数、软件版本和图像缓存。导出时逐一核对了 25 组图像的像素哈希，以及六个模型在每个条件上的正确数与样本数。
