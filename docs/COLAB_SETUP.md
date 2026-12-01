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
