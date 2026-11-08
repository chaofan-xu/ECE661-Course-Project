# 真实 CIFAR-10 CPU 短训练记录

核对日期：2026-11-07（America/New_York）。本次目标“完成 CIFAR-10 下载，跑通真实数据的短训练”已完成。原始记录时间使用 UTC，因此部分 JSON 时间为 2026-11-08；本地日期仍为 11 月 7 日。

## 数据与环境

- 从 [CIFAR-10 官方页面](https://www.cs.toronto.edu/~kriz/cifar.html) 指向的 Python 压缩包下载，重定向至 `https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz`。
- 大小：170,498,071 bytes。MD5：`c58f30108f718f92721af3b95e74349a`，与官方及本机 torchvision 定义一致；SHA256：`6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`。
- 解压并读取官方 50,000 张训练图像，实际形状为 `(50000, 32, 32, 3)`、类型 `uint8`，每类 5,000 张。
- 固定划分种子 661，得到 45,000 train / 5,000 validation，每类分别为 4,500 / 500；校验互斥、完整覆盖及索引副本一致。
- 官方测试文件随完整数据包保留，仅执行字节完整性检查；没有构造 `train=False` 数据集，没有用测试图像/标签训练、选参或计算指标。
- 本机环境：Windows、Python 3.12.14、torch 2.11.0+cpu、torchvision 0.26.0+cpu、NumPy 2.3.3、Pillow 11.3.0。当前工作树使用独立 `.venv/`，`pip check` 通过。

为便于多个工作树复用，数据保存在主检出目录被 Git 忽略的 `data/`，本机绝对位置为：

```text
C:\Users\Chaofan\DUKE\ECE661\Course Project\data
```

其中 `download_manifest.json` 保存下载来源、哈希及训练数据检查结果；`splits/cifar10_s661.npz` 保存实际划分。数据和检查点没有加入普通 Git 历史。

## 本次短训练

使用 `configs/pilot_cpu_real.json`，执行原有共享训练入口，无需修改模型或训练实现：

- 基线 ResNet-20，训练种子 42，batch size 128，float32。
- 保留共享随机裁剪/水平翻转、SGD momentum 0.9、weight decay 0.0001、初始 LR 0.1。
- 两个短 epoch，每个最多 20 个训练 batch，即每轮 2,560 个训练样本曝光；每轮重新从完整 45,000 成员的训练划分中打乱取样。
- 验证不限制 batch，每轮完整计算 5,000 张图像，共 40 个 batch；最后 8 张真实样本补齐后以 mask 排除 padding。
- 原始结果为单种子 CPU pilot，`pilot=true`、`synthetic=false`、`selection_eligible=false`。

| 短 epoch | 训练损失 | 训练准确率 | 验证损失 | 验证准确率 | 训练样本数 | 验证样本数 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2.335789 | 17.8906% | 7.485817 | 11.64% | 2,560 | 5,000 |
| 2 | 2.011193 | 24.3750% | 2.753433 | 16.80% | 2,560 | 5,000 |

最佳检查点来自第二轮。已用 `ResNet20.load_state_dict(..., strict=True)` 重新加载 `best.pt` 并独立重算完整验证集，准确率仍为 16.80%，损失与保存记录一致。另检查了分类头权重确实更新、模型浮点状态有限、SGD momentum 已保存、日志两轮齐全且运行锁正常释放。

这次结果证明真实数据、增强、训练、完整验证、日志及检查点衔接正常。训练仅执行 40 个优化步骤，第一轮验证损失较高；这些指标不能作为 160-epoch 基线结果或充分收敛的依据，也不能用于宣称 TPU 性能或鲁棒性。

## 复现与产物

在本次工作树根目录执行 PowerShell 命令。其他机器将数据路径改为自己的共享目录；若没有本地数据，可添加 `--download` 从官方地址下载。

```powershell
$ece661DataRoot = 'C:\Users\Chaofan\DUKE\ECE661\Course Project\data'
$ece661SplitPath = Join-Path $ece661DataRoot 'splits/cifar10_s661.npz'
.\.venv\Scripts\python.exe -m ece661.train --config configs/pilot_cpu_real.json --data-root $ece661DataRoot --split-path $ece661SplitPath
```

本次运行目录已经存在，重复检查请增加新的 `--name`，例如 `--name baseline_cpu_real_s42_repeat`。`--resume` 可用于恢复同一运行已完成的 epoch，不能用它将本 pilot 转成正式实验。

| 位置 | 内容 |
|---|---|
| `configs/pilot_cpu_real.json` | 可复现的短训练设置；其他字段继承统一默认值 |
| `results/pilots/baseline_cpu_real_s42.json` | 可随 Git 保存的小型结果汇总、环境/源码指纹、数据及产物哈希 |
| `runs/baseline_cpu_real_s42/config.json` | 本机实际使用的完整配置与绝对路径 |
| `runs/baseline_cpu_real_s42/metrics.jsonl` | 原始逐轮指标 |
| `runs/baseline_cpu_real_s42/best.pt`、`last.pt` | 模型、优化器、随机状态和历史 |
| `runs/baseline_cpu_real_s42/verification.json` | 划分、样本数、参数更新和检查点重载验证 |
| `runs/baseline_cpu_real_s42/code/` | 实际训练使用的代码及配置快照 |

本次未启动 TPU，也未执行 160-epoch 正式训练、损坏评估或 FGSM。后续硬件 pilot 仍按 `docs/TPU_SETUP.md` 进行。
