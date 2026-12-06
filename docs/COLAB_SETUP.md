# 在 Google Colab v5e-1 上运行 CIFAR-10 实验

本地分支 `colab_run` 使用现有 `xla` 后端运行 Baseline、Cutout 和 Mixup。训练和兼容性 pilot 都接受 `--tpu-mount`。课程 VM 默认使用 `/mnt/group`，Colab 显式选择 Google Drive 的挂载点 `/content/drive`。各组正式训练使用 160 epochs、batch 128、float32、训练种子 42 和划分种子 661。

已通过本机 CPU 测试。在 PyTorch/XLA 2.9 的 CPU 编译后端复现了原生 BatchNorm 的评估梯度错误。修复后，基线与旋转的完整兼容性 pilot、两组 Mixup 的合成数据短训和 epoch 边界续训均通过。Colab v5e-1 的兼容性和速度以真机 pilot 实测为准。

## 1. 打包与挂载 Drive

在本机仓库根目录用 PowerShell 从本地分支导出源码。

```powershell
New-Item -ItemType Directory -Path artifacts -Force | Out-Null
git archive --format=zip --output=artifacts/ece661-colab-progress.zip colab_run `
  src configs pyproject.toml requirements-cpu.txt requirements-tpu.txt requirements-xla.txt `
  docs/COLAB_SETUP.md scripts/train_progress.py
```

将 ZIP 上传到 Google Drive 的 `My Drive/ECE661-Colab/ece661-colab-progress.zip`。同一正式运行的后续 Colab 会话使用与首次启动一致的训练源码。已有组内固定划分时，可在第一次训练前将 `cifar10_s661.npz` 放到同一 Drive 项目目录的 `splits/` 下。否则，首次运行会按种子 661 创建并保存划分。

在 Colab 的「运行时 → 更改运行时类型」中选择 **v5e-1 TPU** 和 **2026.07 运行时版本**。这版 TPU 镜像的公开软件清单包含 Python 3.12、CPU wheel 的 PyTorch 2.9、torchvision 0.24、PyTorch/XLA 2.9 和 libtpu 0.0.21，与仓库的 XLA 候选后端匹配。使用预装配对的依赖即可。[运行时版本说明](https://research.google.com/colaboratory/runtime-version-faq.html) · [该 TPU 镜像的包清单](https://github.com/googlecolab/backend-info/blob/ec53f93fe44a9cab118dc5451527b18e36e1a643/pip-freeze.tpu.txt)

在 notebook 的代码单元运行以下命令。

```python
from pathlib import Path
from zipfile import ZipFile
from google.colab import drive

drive.mount("/content/drive")
project = Path("/content/drive/MyDrive/ECE661-Colab")
with ZipFile(project / "ece661-colab-progress.zip") as bundle:
    print("Source commit", bundle.comment.decode("ascii"))
    bundle.extractall("/content/ece661-project")

%cd /content/ece661-project
```

## 2. 检查依赖与 TPU

运行以下代码单元。版本不符时先检查是否选到了对应的 TPU 运行时镜像。

```python
import sys
from importlib.metadata import version

assert sys.version_info[:2] == (3, 12), sys.version
expected = {
    "torch": "2.9.0+cpu",
    "torchvision": "0.24.0+cpu",
    "torch-xla": "2.9.0",
    "libtpu": "0.0.21",
}
actual = {name: version(name) for name in expected}
print(actual)
assert actual == expected, "Select the 2026.07 TPU runtime and recheck the versions"
%pip install --no-deps --no-build-isolation -e .
```

用一个独立进程验证 TPU，记录版本、设备、前向和输入梯度对照，以及设备随机状态能否恢复。通过时报告打印 `Pilot passed=True`，设备为 `xla:0`。`Runtime` 同时要求恰好一个 TPU 设备。

如果 pilot 的反向传播报出 `The size of mean should be compatible with feature count`，请确认已经解压修复版 ZIP。PyTorch/XLA 2.9 在评估模式的 BatchNorm 反向传播中会收到空统计量。修复版在 XLA 上需要评估梯度时，用保存的运行均值和方差进行等价计算，保留输入梯度检查及原有训练行为。[PyTorch/XLA 2.9 实现](https://github.com/pytorch/xla/blob/v2.9.0/torch_xla/csrc/tensor_methods.cpp#L2367-L2440)

旧版代码在 Colab v5e-1 上写出了 pilot 报告，基线和旋转的输入梯度相对误差分别为 17.48% 和 17.66%，均超过 2% 门槛。PyTorch/XLA 2.9 在 TPU 上默认可以将 FP32 卷积和矩阵乘法的输入转为 BF16 再相乘。共享 `Runtime` 为卷积前向和矩阵乘法启用 `highest`，兼容性报告和训练元数据会记录 `xla_mat_mul_precision`。卷积反向继续由 XLA 2.9 使用默认精度。在 CPU 上模拟卷积反向的 BF16 舍入时，两种方法的输入梯度误差均低于 1%。用新版在 v5e-1 上重新运行 pilot，按原定 2% 门槛核对真机结果。[PyTorch/XLA 2.9 精度教程](https://docs.pytorch.org/xla/release/r2.9/tutorials/precision_tutorial.html) · [卷积反向的精度设置](https://github.com/pytorch/xla/blob/v2.9.0/torch_xla/csrc/convolution_helper.cpp#L257-L267)

```bash
%%bash
set -euo pipefail
cd /content/ece661-project
export PJRT_DEVICE=TPU
ROOT=/content/drive/MyDrive/ECE661-Colab
mountpoint -q /content/drive
TAG=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$ROOT/environments"
python -m pip freeze > "$ROOT/environments/requirements_$TAG.txt"
python -u -m ece661.pilot --backend xla --tpu-mount /content/drive \
  --output "$ROOT/pilots/compatibility_$TAG.json"
```

## 3. 跑三个完整 epoch 测速

兼容性报告显示 `Pilot passed=True` 后，先用 α=0.2 测速。每轮应记录 `train.samples=44928` 和 `validation.samples=5000`。第一次会下载并校验 CIFAR-10，后续复用 Drive 中的数据。需要为同一 α 重跑测速时，改用一个新的 `RUN`。

```bash
%%bash
set -euo pipefail
cd /content/ece661-project
export PJRT_DEVICE=TPU
ROOT=/content/drive/MyDrive/ECE661-Colab
ALPHA=02  # Use 10 to time alpha=1.0.
RUN="mixup_alpha${ALPHA}_colab_timing_s42"

python -u -m ece661.train --config "configs/mixup_alpha$ALPHA.json" \
  --backend xla --tpu-mount /content/drive \
  --data-root "$ROOT/data" --split-path "$ROOT/splits/cifar10_s661.npz" \
  --output-root "$ROOT/runs" --name "$RUN" --epochs 3 --download

python - "$ROOT/runs/$RUN" <<'PY'
import json
import statistics
import sys
from pathlib import Path

run = Path(sys.argv[1])
rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
meta = json.loads((run / "metadata.json").read_text())
assert meta["status"] == "completed" and meta["pilot"]
assert [row["epoch"] for row in rows] == [1, 2, 3]
assert all(row["train"]["samples"] == 44928 and row["validation"]["samples"] == 5000
           for row in rows)
seconds = [row["train"]["seconds"] + row["validation"]["seconds"] for row in rows]
stable = statistics.mean(seconds[1:])
print(f"Epoch 1 train + validation: {seconds[0]:.1f} s")
print(f"First training step: {rows[0]['train']['first_step_seconds']:.2f} s")
print(f"Epochs 2–3 mean train + validation: {stable:.1f} s/epoch")
print(f"Pilot wall time including startup and saving: {meta['session_seconds']:.1f} s")
print(f"Estimated train + validation time per 160 epochs: {160 * stable / 3600:.2f} h")
print(f"Estimated train + validation time for both runs: {320 * stable / 3600:.2f} h")
PY
```

预留首次编译、保存和会话切换的时间。要实测重启后续训，可以用独立运行名先跑 `--epochs 1 --max-train-batches 5 --max-val-batches 2`，再以相同路径和相同 batch 限制运行 `--epochs 2 --resume`，查看 `attempts.jsonl` 的第二次启动是否从 epoch 2 开始。

## 4. 正式训练与恢复

各组正式训练从一开始就设为 160 epochs，使用各自的运行名，在同一 TPU 型号和运行时版本上顺序执行。新建正式运行时使用独立目录，测速目录带有 `pilot=true`。

进度脚本会在本次启动完成的第一轮、每满 10 轮和最后一轮显示进度条、训练损失、验证损失和验证准确率。用上一版 `ece661-colab-v5e-fp32fix.zip` 启动的运行，可以使用新版 ZIP 和 `--resume` 命令接着训练。

### Baseline 和 Cutout

下面的单元依次训练 Baseline、Cutout 边长 8 和 Cutout 边长 16，复用 Drive 上的 CIFAR-10 数据及 `cifar10_s661.npz`。只启动部分实验时，在 `METHODS` 中保留相应配置名。

```bash
%%bash
set -euo pipefail
PROJECT=/content/ece661-project
cd "$PROJECT"
export PJRT_DEVICE=TPU
ROOT=/content/drive/MyDrive/ECE661-Colab
EPOCHS=160
METHODS=(baseline cutout8 cutout16)
RESUME=()

for METHOD in "${METHODS[@]}"; do
  RUN="${METHOD}_colab_s42"
  printf '\nRun %s\n' "$RUN"
  python -u -m ece661.train --config "$PROJECT/configs/${METHOD}.json" \
    --backend xla --tpu-mount /content/drive \
    --data-root "$ROOT/data" --split-path "$ROOT/splits/cifar10_s661.npz" \
    --output-root "$ROOT/runs" --name "$RUN" --epochs "$EPOCHS" --download "${RESUME[@]}" |
    python -u "$PROJECT/scripts/train_progress.py" --epochs "$EPOCHS"
done
```

三个运行目录分别为 `baseline_colab_s42`、`cutout8_colab_s42` 和 `cutout16_colab_s42`。两个 Cutout 单项都完成后，比较各自 `metadata.json` 的 `best_val_accuracy`，将验证集选出的边长用于 Cutout + Mixup。

### Mixup

下面的单元先用 `ALPHA=02` 跑 α=0.2，随后用 `ALPHA=10` 跑 α=1.0。

```bash
%%bash
set -euo pipefail
cd /content/ece661-project
export PJRT_DEVICE=TPU
ROOT=/content/drive/MyDrive/ECE661-Colab
ALPHA=02  # 02 = alpha 0.2; 10 = alpha 1.0
EPOCHS=160
RUN="mixup_alpha${ALPHA}_colab_s42"
RESUME=()  # Use RESUME=(--resume) to continue this run.

python -u -m ece661.train --config "configs/mixup_alpha$ALPHA.json" \
  --backend xla --tpu-mount /content/drive \
  --data-root "$ROOT/data" --split-path "$ROOT/splits/cifar10_s661.npz" \
  --output-root "$ROOT/runs" --name "$RUN" --epochs "$EPOCHS" --download "${RESUME[@]}" |
  python -u scripts/train_progress.py --epochs "$EPOCHS"
```

### 保存结果与续训

以下文件会直接保存到 Drive 的 `ECE661-Colab/runs/运行名/`。

- `metrics.jsonl` 记录每个 epoch 的训练与验证指标及耗时。
- `metadata.json`、`config.json`、`attempts.jsonl` 记录环境、配置、状态和恢复次数。
- `last.pt` 是最近一个完整 epoch 的检查点，包含模型、优化器和随机状态。`best.pt` 对应最高验证准确率。
- `split.npz`、`code/` 分别保存实际划分和源码快照。

会话被回收后，重新选择同一 TPU 和运行时版本，挂载 Drive、解压同一份 ZIP 并安装项目。有 `last.pt` 时，在 `METHODS` 中只保留需要恢复的一组，例如 `METHODS=(cutout8)`，或者将 Mixup 单元的 `ALPHA` 设回对应实验，再设 `RESUME=(--resume)`。程序将校验配置、源码、划分及包版本，从 `last.pt` 的下一轮开始。启动尚未训练的实验时使用 `RESUME=()`。首次保存前中断时，使用新运行名重启。若程序提示 `.running.lock` 仍在，确认旧进程已经退出后，才移除该运行目录中的锁文件。一个运行目录只由一个会话写入。

两组均完成 160 epochs 后按 `best_val_accuracy` 选 α，官方测试集留到选优之后。报告中记录实际为 Colab v5e-1/PyTorch-XLA；如果跟其他后端或 TPU 型号的结果比较，注明平台差异和所用环境。[Colab 会话限制](https://research.google.com/colaboratory/faq.html#resource-limits)

## 5. 在验证集上评估五种损坏

按第 1、2 节挂载 Drive、解压现有项目 ZIP 并安装项目，再将仓库中的 `scripts/evaluate_corruptions.py` 上传到 Drive 的 `My Drive/ECE661-Colab/evaluate_corruptions.py`。下方单元安装固定版本的 `imagecorruptions` 和无图形界面的 OpenCV，使用该 TPU 镜像预装的 NumPy、SciPy、Pillow 和 scikit-image。[Colab TPU 镜像包清单](https://github.com/googlecolab/backend-info/blob/ec53f93fe44a9cab118dc5451527b18e36e1a643/pip-freeze.tpu.txt) · [imagecorruptions 1.1.2](https://pypi.org/project/imagecorruptions/1.1.2/)

下方用四个检查点演示验证集评估。若需纳入 Rotation 和 Cutout + Rotation，可将第 6 节列出的对应路径追加到 `CHECKPOINTS`，也可以在第二次运行时只传入这两个路径。两次运行使用相同的 `OUT`、划分、种子和 Colab 环境，后加入的模型会复用同一批损坏图像。脚本核对检查点的划分哈希，并复用训练器的分类评估函数。

```bash
%%bash
set -euo pipefail
cd /content/ece661-project
export PJRT_DEVICE=TPU
ROOT=/content/drive/MyDrive/ECE661-Colab
OUT="$ROOT/evaluations/corruption_validation_s661"
CHECKPOINTS=(
  "$ROOT/runs/baseline_colab_s42/best.pt"
  "$ROOT/runs/cutout16_colab_s42/best.pt"
  "$ROOT/runs/mixup_alpha10_colab_s42/best.pt"
  "$ROOT/runs/cutout16_mixup_alpha10_colab_s42/best.pt"
)

python -m pip install --no-deps 'imagecorruptions==1.1.2' 'opencv-python-headless==4.12.0.88'
python -u "$ROOT/evaluate_corruptions.py" \
  --backend xla --tpu-mount /content/drive --batch-size 128 \
  --data-root "$ROOT/data" --split-path "$ROOT/splits/cifar10_s661.npz" \
  --output-dir "$OUT" --corruption-seed 661 --checkpoint "${CHECKPOINTS[@]}"
```

以上命令默认使用训练分区中固定的 5,000 张验证图像，在 CPU 上生成 Gaussian noise、shot noise、impulse noise、brightness 和 contrast，各使用第 1 至 5 档强度。验证报告中 `official_test_used` 为 `false`，准确率以 0–1 的比例保存。

- `report.json` 保存每个模型的检查点哈希、所选轮次、训练配置、干净验证指标、25 个条件的准确率、正确数、样本数、损失与耗时，以及每次完成的评估会话记录。汇总包括 25 条件的非加权平均准确率、按损坏类型和强度分组的平均值，以及相对干净验证准确率的下降值。
- `conditions.csv` 记录逐模型、逐条件的指标及损坏图像哈希，可直接用于绘图或汇总。
- `images/` 保存 25 个条件的原始 `uint8` 图像数组，共约 366 MiB。报告记录每批图像的种子和哈希。输出目录还包含划分文件及评估脚本快照。

评估中断后，使用相同参数重新运行单元。脚本复用已保存的损坏图像和已完成的结果。确认旧评估进程已经退出后，可以清理该输出目录中残留的 `.running.lock`。

## 6. 官方测试集的六模型损坏评估

完成验证选优后，从仓库根目录执行下列 Bash 命令。将 `DATA_ROOT`、`SPLIT_PATH` 和 `RUNS_ROOT` 设为实际位置。数据目录中应已有官方 CIFAR-10 Python 数据包，`SPLIT_PATH` 指向训练时保存的 `cifar10_s661.npz`，`RUNS_ROOT` 包含各运行目录。用原训练划分的 SHA-256 核对检查点来源，评估样本取自官方测试分区。六个权重及其哈希见 [已选模型](../results/fgsm_cpu_s42/selection.json) 和 [检查点记录](../results/fgsm_cpu_s42/report.json)。

本次 CPU 运行使用 Python 3.12、仓库固定的 CPU 依赖和以下损坏评估包。在已激活的 CPU 项目环境中安装：

```bash
python -m pip install "imagecorruptions==1.1.2" "opencv-python==4.11.0.86" \
  "scikit-image==0.25.2" "scipy==1.16.3" "setuptools==80.9.0" "numpy==2.3.3" "Pillow==11.3.0"
```

```bash
python -m scripts.evaluate_corruptions --split test --backend cpu \
  --data-root "$DATA_ROOT" --split-path "$SPLIT_PATH" \
  --output-dir artifacts/corruption_test_s42 --corruption-seed 661 --batch-size 128 \
  --checkpoint "$RUNS_ROOT/baseline_colab_s42/best.pt" \
    "$RUNS_ROOT/cutout16_colab_s42_retrain_numpy233/best.pt" \
    "$RUNS_ROOT/mixup_alpha10_colab_s42/best.pt" \
    "$RUNS_ROOT/cutout16_mixup_alpha10_colab_s42/best.pt" \
    "$RUNS_ROOT/rotation_w05_colab_s42/best.pt" \
    "$RUNS_ROOT/cutout16_rotation_w05_colab_s42/best.pt"
```

首次测试应使用独立于验证评估的输出目录。报告会标记 `dataset=cifar10_test`、`official_test_used=true`，每个模型的 `clean_test` 和每个损坏条件各统计 10,000 张图像。可以先传入已获得的检查点，再以相同设置和输出目录传入其余模型。脚本核对数据、环境和种子，复用相同的损坏图。完整的 `conditions.csv` 有 150 条记录，`report.json` 包含每个模型跨 25 个条件的等权平均准确率。

本次已按上述设置在 CPU 上完成六模型评估。本机 `RUNS_ROOT` 为 `artifacts/corruption_inputs/runs`，两种 Rotation 的 `best.pt` 已与此前 FGSM 记录的 SHA-256 核对。完整数据、六模型曲线及海报见[官方测试集损坏评估报告](../results/corruption_test_s42/README.md)。
