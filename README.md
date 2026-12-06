# ECE 661 · ResNet-20 正则化与鲁棒性

[英文课程报告（PDF）](Report/regularization_robustness.pdf) · [报告 LaTeX 源文件包](Report/report_latex_source.zip) · [课程海报（PDF）](results/corruption_test_s42/poster/ECE661_Project_Poster.pdf) · [可编辑海报（PowerPoint）](results/corruption_test_s42/poster/ECE661_Project_Poster.pptx)。六个已选模型的[损坏评估和分强度分析](results/corruption_test_s42/README.md)使用官方测试集，与[白盒 FGSM 评估](results/fgsm_tpu29_s42/README.md)使用相同的已选检查点。

项目已具备共享训练管线、CIFAR ResNet-20、基线、Cutout、Mixup 与 Cutout + Mixup，以及 CPU/TPU pilot 入口。基线已通过本机单元检查及真实 CIFAR-10 短训练；Mixup 的实际检查范围见 [验证记录](docs/VALIDATION.md)。TPU 环境安装、算子兼容、耗时、收敛和本组额度均需在真实课程 VM 上确认。

## 本机快速开始

使用 Python **3.11 或 3.12**。Windows PowerShell：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m ece661.train --config configs/smoke_cpu.json
.\.venv\Scripts\python.exe -m ece661.pilot --backend cpu --output artifacts/cpu_compatibility.json
```

如果电脑只安装了其他版本，先安装 Python 3.11/3.12；不要用系统 3.14 解释器安装这套固定依赖。Linux/WSL 下用 `python3.12 -m venv .venv` 和 `.venv/bin/python` 执行同样的模块命令。运行名和 pilot 输出不得重复，重跑时指定新的 `--name` 或 `--output`。

合成数据 smoke 只检查程序是否运转。真实 CIFAR-10 的短流程：

```powershell
.\.venv\Scripts\python.exe -m ece661.train --config configs/baseline.json --name baseline_cpu_pilot --epochs 2 --max-train-batches 5 --max-val-batches 2 --download
```

首次下载约 163 MiB；数据、划分及日志均被 Git 忽略。下载需要网络，已存在的数据会校验完整性。训练代码只读取官方训练分区，独立测试分区不参与训练、验证或选参。

2026-11-07 已完成真实数据 CPU pilot：每轮训练 20 个 batch，完整验证 5,000 张图像，共两轮。配置为 `configs/pilot_cpu_real.json`；数据复用主检出目录的共享 `data/`，路径覆盖、原始产物和结果说明见 [真实数据 pilot 记录](docs/REAL_DATA_PILOT.md)。该短训练用于验证管线，正式训练仍为 160 epochs。

## 在课程 TPU 上运行

按 [TPU 环境与首次 pilot 指南](docs/TPU_SETUP.md) 连接已创建的 v6e-1 VM。安装入口为 `bash scripts/setup_tpu.sh --install`，默认运行脚本只检查。首选候选为 TorchTPU 0.2.0 / torch 2.11.0；旧 XLA 在独立虚拟环境中显式选择。后台不会自动预留 TPU。

激活环境并通过 CPU/TPU 对照后，正式基线命令为：

```bash
python -m ece661.train --config configs/baseline.json --backend torchtpu \
  --data-root /mnt/group/ece661/data \
  --split-path /mnt/group/ece661/splits/cifar10_s661.npz \
  --output-root /mnt/group/ece661/runs --name baseline_s42 --download
```

Cutout 使用 `configs/cutout8.json` 或 `configs/cutout16.json`，同样提供上述三个共享路径和后端。正式命令不含 pilot 的 batch 限制，训练 160 epochs。先按默认 **$150 TPU 上限、20% 评估与恢复预留**核对实际余额和 pilot 成本，再开展完整实验。

## 在 Google Colab TPU 上运行

本地分支提供 [Colab v5e-1 Mixup 指南](docs/COLAB_SETUP.md)，使用 XLA 后端和显式 Drive 挂载点。指南包含环境校验、3-epoch 测速、两组正式训练与断点恢复命令。

## 共享协议与保存内容

- CIFAR 风格 ResNet-20：3×3 stem，16/32/64 三阶段，每阶段 3 个残差块，Option-A shortcut，10 类分类头。输入为 `[0,1]` float32 像素，归一化在模型内部，方便后续像素空间 FGSM。
- `split_seed=661` 固定分层划分 45,000/5,000，每类验证 500 张。训练种子 `seed=42` 与划分种子独立。NPZ 保存索引、种子和标签指纹；每次读取检查完整覆盖、互斥及可重现性。
- 共享增强：padding=4 随机裁剪及水平翻转。SGD：batch 128、LR 0.1、momentum 0.9、weight decay 1e-4；第 **80、120 个 epoch 开始**分别降至 0.01、0.001，epoch 从 1 计数。
- 训练 `drop_last=True` 保持固定形状：45,000 中每个完整 epoch 处理 44,928 张，随机顺序中末尾 72 张略过，每个 epoch 重新打乱。验证最后一批补齐到 128，用 mask 排除补齐项，完整验证仍计 5,000 张。该批处理细节需在 pilot 后随协议固定。
- Cutout 每图一个 mask，原始像素以通道均值填充；中心可以位于边缘，方形在边界裁切。所有方法使用相同精度和数据划分。
- Mixup 每个训练 batch 采样一个 `lambda ~ Beta(alpha, alpha)`，输入插值与双标签交叉熵使用同一 lambda、同一配对排列。Beta 和排列在 CPU 上用已有检查点保存的随机状态生成，再传到训练设备；Cutout + Mixup 复用同一目标函数，输入在共享 trainer 中先做 Cutout。验证不执行这两种增强。
- `rotation_pilot.json` 提供 C 同学的兼容性入口：未旋转图分类损失，加权四个方向旋转损失均值。四次额外前向/反向都计入训练耗时。该入口不代表 C 同学已完成正式实验。

每个 `output_root/name/` 保存以下内容：

| 文件 | 含义 |
|---|---|
| `config.json` | 包含默认值和命令行覆盖的完整配置 |
| `metadata.json` | 软件版本、设备、划分/源码指纹、运行状态、pilot 标志；实际费用默认为未知 |
| `code/` | 本次运行的源码、配置和依赖快照 |
| `split.npz` | 本次真实数据使用的划分副本 |
| `metrics.jsonl` | 每 epoch 分类/辅助损失、训练和验证准确率、样本数、LR 和同步后的耗时 |
| `last.pt` / `best.pt` | 最后 epoch / 最高验证准确率的模型、SGD momentum、随机状态及历史记录 |
| `attempts.jsonl` | 开始/恢复记录 |
| `failure.json` | 失败类型与时间，失败运行同时更新 metadata 状态 |

首步耗时包含可能的编译，训练 epoch 耗时包含数据加载和旋转计算，验证另计；`session_seconds` 包含该次进程的初始化和检查点写入。恢复后的累计费用与完整墙钟时间需结合所有尝试和平台记录，不能只看最后一次会话。没有根据本机耗时估算 TPU 费用。

## 断点续训

重复原命令并加 `--resume`，配置和运行名保持一致。恢复发生在已完成的 epoch 边界，未保存的 epoch 会重新执行。

```powershell
.\.venv\Scripts\python.exe -m ece661.train --config configs/smoke_cpu.json --resume
```

恢复校验源码、关键软件版本、划分和配置，仅允许调整总 epochs 与下载开关；不能把短 pilot 延长后冒充正式实验。正式训练应一开始就指定 160 epochs。配置变化应使用新的运行名。仅加载本组可信的检查点；检查点含 Python/NumPy 随机状态，使用 PyTorch 的 pickle 格式。

若进程被强制终止，锁文件可能保留。确认旧进程已退出后，再手动删除该运行目录的 `.running.lock` 并恢复。正常退出及异常会自动移除锁；存在运行目录时不会覆盖已有结果。

## B / C 同学的接口

| 模块 | 接口 |
|---|---|
| `ece661.models` | `ResNet20(rotation_head=False)`；`forward(pixels)` 只返回分类 logits；`rotation_logits(pixels)` 用于辅助任务 |
| `ece661.data` | `build_datasets(...)`；`load_or_create_split(...)`；不提供训练期 test loader |
| `ece661.config` | `TrainConfig`；JSON 未指定字段继承统一默认值，拼写错误直接报错 |
| `ece661.objectives` | `register_objective(name, function)`；函数接收 `(model, images, labels, config)` 并返回 `LossOutput` |
| `ece661.train` | `run(config, resume=False)`；统一验证、日志及检查点，不需各写一套 trainer |

`mixup` / `cutout_mixup` 已在 `ece661.objectives.OBJECTIVES` 中注册，均使用 `mixup_objective`，可以直接通过原有 `python -m ece661.train` 入口运行。`mixup_alpha`、`cutout_length` 和 `rotation_weight` 的组合会被校验，防止遗漏参数或误启用其他方法。混合或辅助方法的训练准确率仅为原标签诊断值；选优一律使用未混合、未旋转的分类验证准确率。

### B 同学的实验配置

| 配置 | 用途与状态 |
|---|---|
| `configs/mixup_alpha02.json` | Mixup，alpha=0.2，运行名 `mixup_alpha02_s42` |
| `configs/mixup_alpha10.json` | Mixup，alpha=1.0，运行名 `mixup_alpha10_s42` |
| `configs/cutout_mixup.json` | 组合的待选参模板；两个参数暂为 0，直接加载会报错，不会启动训练 |

未指定字段继承 `TrainConfig` 默认值，包括 160 epochs、batch 128、训练种子 42 和划分种子 661；JSON 文件之间没有继承关系。组合仅在两个 Cutout 和两个 Mixup 单项正式实验完成后，分别依据完整验证集准确率确定 `cutout_length`（8 或 16）与 `mixup_alpha`（0.2 或 1.0），再填写模板。在运行记录中保留所选单项的运行名、最佳验证准确率及对应检查点，不再搜索组合参数，也不能用测试集选参。

安装本机环境后，可先执行以下真实数据短训练；这是限制训练及验证 batch 数的功能检查，不能用于正式选参：

```powershell
.\.venv\Scripts\python.exe -m ece661.train --config configs/mixup_alpha02.json --name mixup_alpha02_cpu_pilot --epochs 2 --max-train-batches 5 --max-val-batches 2 --download
```

另一 alpha 使用 `configs/mixup_alpha10.json` 和不同运行名。正式 TPU 实验仍须先通过硬件 pilot 并冻结协议，再将上文基线命令中的 `--config` 与 `--name` 替换为相应 Mixup 配置和运行名，保留共享路径及后端参数，不添加短训练限制。组合模板填好选定参数后使用同一个入口。

若后续注册器使用额外模块，放入 `src/ece661/` 顶层以纳入源码快照，并通过自己的 Python 入口先注册后调用 `run`。旋转推理使用分类 `forward`，无需调用旋转头。两档 Rotation、Cutout + Rotation 和六模型 FGSM 已完成，结果见下节；损坏测试及团队最终报告需另行汇总。

## C / Kaixiang 的 Rotation 与 FGSM

运行指南见 [KAIXIANG_RUNBOOK](docs/KAIXIANG_RUNBOOK.md)，Colab 入口为
[Rotation experiments](notebooks/Kaixiang_Rotation_Experiments.ipynb)，支持从头训练、断点续训和只读结果。
新增两档正式旋转配置、待验证选参的组合模板、CPU 短训练配置、验证集选参工具、分类梯度检查和 FGSM 的 validation/test 评估入口。
使用 `python -m ece661.fgsm --help` 查看参数；最终测试评估要求完整正式训练记录，
本地 pilot 需显式使用 `--allow-pilot`，且不能用于官方测试集。

图表入口为 `python -m ece661.plots`，可选依赖见 `requirements-plots.txt`。
2026-12-02：两组 Rotation 在 Colab v5e-1 上均完成 160 epochs。

| Rotation weight | Best validation accuracy | Best epoch |
|---|---:|---:|
| 0.1 | 90.78% | 119 |
| 0.5 | **90.98%** | 89 |

按验证集选择权重 **0.5**。这是一组固定种子的验证结果；最终测试另见下方 FGSM 报告。
结果说明、曲线及来源见 [Rotation results](results/rotation/README.md)，
带输出的运行记录见 [completed notebook](notebooks/Kaixiang_Rotation_Experiments_Completed.ipynb)。
模型、完整逐轮日志及划分文件保存在 Drive；Git 中仅保存代码、必要摘要和源码归档。
Cutout + Rotation（length 16、weight 0.5）已完成 160 epochs，最佳验证准确率为 **91.54%**。
六个最终模型已在同一 **CPU / PyTorch 2.11** 环境完成全部 10,000 张测试图像、五档 epsilon 的 FGSM 评估；
模型训练使用 **TPU / PyTorch-XLA 2.9**。报告需分别记录训练和评估环境，不把 CPU 评估耗时当作 TPU 训练耗时。

- [Six-model FGSM results, CSV and curves](results/fgsm_cpu_s42/README.md)
- [Executed FGSM notebook with outputs](notebooks/Kaixiang_FGSM_Completed.ipynb)
- [Cutout + Rotation records and training curves](results/cutout_rotation/README.md)
- [Cutout + Rotation training/resume notebook](notebooks/Kaixiang_Cutout_Rotation.ipynb)

CPU 结果可用于报告，无需为了报告重训或等待 TPU 配额。
[TPU 2.9 评估 notebook](notebooks/Kaixiang_FGSM_TPU29.ipynb)用于复现。
后续六模型 TPU 复测也已完成，见 [TPU 结果与曲线](results/fgsm_tpu29_s42/README.md)
及 [带输出的 TPU notebook](notebooks/Kaixiang_FGSM_TPU29_Completed.ipynb)。
2026-12-06 已更新为完整 Run all 记录，包含环境准备、模型校验、结果表和嵌入曲线；
8 个代码格均执行完成，无错误输出。测试阶段正常复用已完成的六模型结果。
两套评估的模型和数据哈希一致，clean accuracy 一致，但 FGSM 最大相差 **2.19 个百分点**。
报告若采用 TPU 结果，应使用完整的 TPU 表格和曲线；CPU 结果保留为独立对照。

## 官方测试集损坏评估

六个已选模型均已在本机 CPU 上完成官方 CIFAR-10 测试集的损坏评估。五种损坏各有五档强度，每个条件覆盖全部 10,000 张测试图像。Mixup 的 25 条件平均准确率最高（44.03%），Rotation 在脉冲噪声上平均最好（31.09%），Cutout-16 在亮度变化上平均最好（85.37%）。[实验报告、150 条逐条件结果与海报图表](results/corruption_test_s42/README.md) · [评估复现命令](docs/COLAB_SETUP.md#6-官方测试集的六模型损坏评估)。

## 来源与当前范围

模型和目标函数按方案独立编写，未复制外部训练仓库。方法依据：[ResNet](https://arxiv.org/abs/1512.03385)、[Cutout](https://arxiv.org/abs/1708.04552)、[旋转辅助任务](https://arxiv.org/abs/1906.12340)。数据及标准增强由 torchvision 提供。课程要求见 `AGENTS.md` 与 `Proposal/`；proposal 的既有 AI 披露和计划保持原文，最终报告应按实际代码辅助使用情况另行披露。
