# 本地验证记录

最新状态（2026-11-07）：完整 CIFAR-10 下载与校验、真实数据两轮 CPU 短训练、每轮完整 5,000 张验证及检查点重载验证均已通过。详见 [真实数据 pilot 记录](REAL_DATA_PILOT.md) 和 `results/pilots/baseline_cpu_real_s42.json`。以下为 2026-10-26 的历史验证记录，未执行项应按当时日期理解。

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
