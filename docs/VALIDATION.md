# 本地验证记录

最新状态（2026-11-11）：Mixup 与 Cutout + Mixup 已接入共享训练入口；固定 CPU 依赖下的 **19 项 unittest 全部通过**，两种方法的合成数据命令行 smoke 均完成。尚未执行这两种方法的真实 CIFAR-10 短训练或正式训练，也未启动 TPU。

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
