# 本地验证记录

最新状态：已核验九个下载的正式检查点，完整 5,000 张验证图像均复现保存的准确率。六个选定模型已分别完成 CPU/PyTorch 2.11 与 TPU/PyTorch-XLA 2.9 的全测试集 FGSM，均为 10,000 张图像、五档 epsilon。模型/数据哈希与 clean accuracy 一致，FGSM 最大相差 2.19 个百分点。见 [CPU results](../results/fgsm_cpu_s42/README.md) 与 [TPU results](../results/fgsm_tpu29_s42/README.md)。下文按日期保留早期检查记录，不代表当前实验仍未完成。

## Saved TPU notebook verification (2026-12-06)

The user downloaded the completed Run all notebook from Colab. Its eight code
cells have execution counts 1 through 8 and no error outputs. The setup and
download stages now have saved output; the helper-definition cell intentionally
has none. The HTML table contains all six models and five conditions, matching
the committed TPU report. The curve is embedded as PNG. The export cell reached
its success message after the ZIP integrity assertion. Evaluation reused the
existing six completed results, so this is not an independent repeat.

The exact downloaded notebook is stored at
`notebooks/Kaixiang_FGSM_TPU29_Completed.ipynb`; its checksum and comparison checks
are in `results/fgsm_tpu29_s42/notebook_verification.json`.

## Mixup 本机验证（2026-11-11）

本机 Windows，Python 3.12.13，torch 2.11.0+cpu、torchvision 0.26.0+cpu、NumPy 2.3.3、Pillow 11.3.0。验证环境位于被忽略的 `.venv-check/`，使用本机缓存的 Python 包创建隔离环境，并按未修改的 `requirements-cpu.txt` 安装依赖。当前环境的解释器为 `.venv-check/python.exe`；README 的通用 `.venv/Scripts/python.exe` 路径需相应替换。

```powershell
.\.venv-check\python.exe -c "import sys, torch, unittest; torch.set_num_threads(1); suite = unittest.defaultTestLoader.discover('tests'); result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite); sys.exit(not result.wasSuccessful())"
.\.venv-check\python.exe -m compileall -q src tests
.\.venv-check\python.exe -m pip check
git diff --check
```

- 保留原有检查，新增 Mixup 参数冲突与配置协议检查、同一 lambda 和配对排列对应的输入及双标签损失检查，并核对模型参数和输入的梯度；固定 lambda 为 0、0.25、1，覆盖两个 alpha。
- 通过真实 `train_epoch` 检查两张图使用不同 Cutout 区域后才混合，只执行一次分类前向；验证流程禁止调用 Cutout 或 Mixup，padding 仍不计入指标。
- 连续两 epoch 与一 epoch 保存后恢复的比较扩展到 Cutout、Mixup、Cutout + Mixup：CPU 单线程、合成数据下，模型参数、SGD momentum、训练与验证损失、准确率及样本数逐项完全相等。这不是 TPU 恢复结果。
- 两个 Mixup 正式配置继承统一协议；组合配置中的 0 是待选参占位值，直接加载会被拒绝。测试通过替换参数验证合法组合，不要求未来填写真实选优结果后仍保留占位值。

另外实际执行了原有命令行入口：

```powershell
.\.venv-check\python.exe -m ece661.train --config artifacts/mixup_cpu_verified.json
.\.venv-check\python.exe -m ece661.train --config artifacts/cutout_mixup_cpu_verified.json
```

这两份被忽略的本机 smoke 配置分别从 `configs/mixup_alpha02.json`、`configs/cutout_mixup.json` 生成，覆盖为 CPU、2 epochs、batch 8、单线程、合成训练 16 张及验证 11 张；组合只为功能检查临时使用 alpha=0.2、Cutout 长度 8，不代表验证集选优。两种方法均完成训练、含 padding 的验证以及配置、源码快照、日志和检查点保存。产物位于 `runs/mixup_cpu_verified/` 与 `runs/cutout_mixup_cpu_verified/`，均标记为 `synthetic=true`、`pilot=true`、`selection_eligible=false`、`official_test_used=false`，不纳入普通 Git 历史。

`compileall`、`pip check` 和 `git diff --check` 均通过。本次没有下载或加载真实 CIFAR-10，没有使用官方测试分区，没有进行参数选优、160-epoch 正式训练、损坏评估或 FGSM。TPU 上的 Mixup 张量插值、索引、编译与耗时仍须硬件 pilot 核对；本机通过不代表硬件已验证。

## 历史基线验证记录

2026-11-07：完整 CIFAR-10 下载与校验、真实数据两轮 CPU 短训练、每轮完整 5,000 张验证及检查点重载验证均已通过。详见 [真实数据 pilot 记录](REAL_DATA_PILOT.md) 和 `results/pilots/baseline_cpu_real_s42.json`。以下为 2026-10-26 的历史验证记录，未执行项应按当时日期理解。

日期：2026-10-26，America/New_York。范围：同学 A 的本地共享管线与 TPU 安装脚本。用户确认尚未创建 TPU 会话，本轮不执行付费资源操作。

## 已执行

本机 Windows，Python 3.12.14，torch 2.11.0+cpu、torchvision 0.26.0+cpu、NumPy 2.3.3、Pillow 11.3.0。依赖安装于仓库被忽略的 `.venv/`，`pip check` 通过。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m compileall -q src tests
.\.venv\Scripts\python.exe -m pip check
git diff --check
```

**15 项 unittest 全部通过**，覆盖：ResNet-20 结构、模型内归一化及输入梯度；固定分层划分的互斥、覆盖、指纹与种子校验；训练期不请求官方测试分区；Cutout 均值填充；旋转四方向目标与两类头梯度；LR 边界；尾批 padding 指标；运行名保护；错误状态；拒绝不匹配恢复时保留原记录；禁止 pilot 转正式实验。

其中断点测试在 CPU 单线程、合成数据和 Cutout 下比较“连续两 epoch”与“一 epoch 保存后恢复至第二 epoch”，模型参数、SGD momentum、损失及准确率均逐项完全相等。这不是 TPU 恢复结果。

执行了真实命令行入口：

```powershell
.\.venv\Scripts\python.exe -m ece661.train --config configs/smoke_cpu.json --name smoke_cpu_verified
.\.venv\Scripts\python.exe -m ece661.train --config configs/smoke_cpu.json --name smoke_cpu_verified --resume
.\.venv\Scripts\python.exe -m ece661.pilot --backend cpu --output artifacts/cpu_compatibility.json
```

合成数据两 epoch smoke 完成，16 个训练样本、11 个验证样本，后者包含 padding 尾批。检查点、日志、配置、源码快照和恢复入口均正常。已完成的运行再次恢复会核对状态后直接返回，不额外训练。

CPU 兼容性 pilot 的 baseline、rotation、输入梯度和随机状态 round-trip 均通过；CPU/CPU logits 最大绝对误差及梯度相对误差均为 0。计时使用 batch=8 的合成像素，仅反映本机功能检查，不代表 TPU 性能、真实 CIFAR-10 精度或收敛。原始产物位于被忽略的 `runs/smoke_cpu_verified/` 和 `artifacts/cpu_compatibility.json`。

安装脚本的 Bash 语法、两种后端的 `--plan`、帮助入口及三个内嵌 Python 块的静态编译已通过；另以模拟包元数据检查版本漂移、缺失依赖和不支持的实际虚拟环境 Python。没有在本机导入 TPU 插件来冒充设备探测。

确认 `.env`、两种虚拟环境、数据目录、检查点和实验原始产物都被 Git 忽略；没有读取 API key，也没有更改 proposal 的历史披露。

## 截至 2026-10-26 尚未执行

- 尝试从 CIFAR-10 官方服务器下载完整数据；下载持续缓慢，已停止并清理未完成文件。**未完成真实 CIFAR-10 数据加载/训练 pilot**。划分与数据访问边界测试使用构造标签及模拟图像 I/O，不能替代真实数据验证。
- 尚未登录课程 CLI、查询余额、创建或停止 TPU 会话；尚未在 Linux TPU VM 安装候选环境。
- 尚未验证原生 TorchTPU / 旧 XLA 的 ResNet 算子、输入梯度、随机状态恢复、编译与完整 epoch 耗时，软件版本因此仍是候选配置。
- 尚未进行任何 160-epoch 正式训练、Mixup、损坏评估、FGSM 或测试集比较。

真实数据和 TPU 后续步骤见 [TPU 指南](TPU_SETUP.md)。硬件 pilot 通过后记录实际镜像、Python/依赖锁定版本、平台用量、CPU/TPU 误差和批处理细节，再冻结共享协议。

## Kaixiang 更新（2026-12-01）

在 Colab latest 上创建独立 Python 3.12.15 环境，使用仓库固定的 PyTorch 2.9.0+cpu /
torchvision 0.24.0+cpu / PyTorch-XLA 2.9.0 / libtpu 0.0.21 / NumPy 2.3.3 /
Pillow 11.3.0。`pip check` 通过；`python -m unittest discover -s tests -v`
实际运行 **32 项测试，全部通过（10.897 秒）**。这批测试运行在 Colab 的 CPU 上，不能
替代独立的 TPU 硬件 pilot。环境安装入口为 `scripts/setup_colab_xla.py`。

新增覆盖包括 Rotation 和 Cutout + Rotation 的 epoch 恢复一致性、FGSM 自身白盒梯度、
像素范围与 epsilon 约束、尾批 padding、epsilon=0 与 clean 结果一致、正式测试前拒绝
pilot 检查点、验证分区读取、评估结果复用和基于完整验证记录的单项选参。

Windows 本机已完成两种方法的合成数据 smoke 和真实 CIFAR-10 短训练（两轮，每轮
五个训练 batch，完整 5,000 张验证图像）；重载最佳模型后复算一致。真实记录见
`results/pilots/kaixiang_cpu_validation_s42.json`。128 张验证图像上的 FGSM 检查及
PNG/SVG 绘图已完成。这些均为功能 pilot，没有运行官方测试分区。

同一 Colab v5e-1 上，实际 XLA 设备 pilot 已通过，原始报告为
`results/pilots/kaixiang_colab_xla_compatibility.json`（UTC 2026-12-02，对应
America/New_York 2026-12-01）。baseline / rotation 的目标输入梯度相对误差分别
为 0.755% / 0.971%；训练后分类 FGSM 输入梯度误差为 0.752% / 0.761%，均低于
2% 门槛。前向输出与 loss 对照、像素扰动范围及设备随机状态 round-trip 均通过。
`precision=float32`，`xla_mat_mul_precision=highest`。该合成图像检查不证明真实
CIFAR-10 收敛；完整 epoch 速度需另看真实数据计时。

## Rotation formal results (2026-12-02)

The supplied executed notebook records both Rotation configurations as completed
at 160 epochs. The report read 320 epoch records, validated the completed runs
and selected checkpoints, and generated the summary and learning curves.

| Weight | Best validation accuracy | Best epoch | Last validation accuracy |
|---|---:|---:|---:|
| 0.1 | 90.78% | 119 | 90.50% |
| 0.5 | 90.98% | 89 | 90.78% |

The weight-0.5 run resumed after epoch 37. Its final curves include epochs 1–160.
The notebook's saved outputs contain no unresolved errors. An initial plotting
failure caused by the inherited Colab inline backend was resolved by setting
`MPLBACKEND=Agg` for the plotting subprocess; this was also reproduced and
checked locally against archived real epoch records.

Evidence is in `results/rotation/README.md` and the completed notebook. These
results were checked from the supplied notebook; the final Drive checkpoints
and full 320-row metrics file have not been independently downloaded to this
checkout. All accuracies above are validation results for seed 42. Official test
accuracy, the formal combination run, and six-model FGSM remain outstanding.

Before the GitHub handoff, `python -m unittest discover -s tests -v` passed
40 tests in 49.188 seconds on the local CPU environment. The eight notebook
workflow checks cover fresh training, checkpoint resume, completed-run reuse,
read-only results, log append behavior, stale-lock protection and retraining
under a new run name. Training source/configuration/dependency hashes still
match the archived source bundle. `git diff --check` passed.
