# TPU 环境与首次 pilot

核对日期：2026-10-26（America/New_York）。本文件说明如何在课程已经创建的单芯片 v6e-1 VM 上安装共享管线。仓库准备工作不会自动启动付费会话；真实额度、VM 镜像和 TPU 结果仍需在课程平台核实。

## 后端与版本候选

Google 在 2026-10-22 更新的 [PyTorch on Cloud TPU](https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu) 将 TorchTPU 列为新任务的推荐后端。旧 [PyTorch/XLA 文档](https://docs.pytorch.org/xla/release/r2.9/index.html) 已标记弃用，并提示 2026-11-15 归档。因此本仓库提供原生 `torchtpu` 入口，并保留显式选择的 `xla` 兼容后端。课程网页没有承诺其 VM 已安装哪种后端。

| 用途 | Python | torch | torchvision | TPU 插件 | libtpu |
|---|---|---|---|---|---|
| CPU 检查、原生 TPU 候选 | 3.11 / 3.12 | 2.11.0+cpu | 0.26.0+cpu | torch_tpu 0.2.0 | 0.0.50 |
| 旧 XLA 兼容候选 | 3.11 / 3.12 | 2.9.0+cpu | 0.24.0+cpu | torch_xla 2.9.0 | 0.0.21 |

原生插件的发布 wheel 元数据要求 `torch>=2.11.0,<=2.15.0`、`numpy>=2`、`libtpu>=0.0.50`；`torchvision 0.26.0` 要求 `torch==2.11.0`。原生 wheel 面向 Linux x86_64、glibc ≥2.31。上述组合是有来源的候选配置，尚未通过本组 v6e-1 实测。不要把“依赖可解析”当作 TPU 可运行或模型已收敛。

两种 TPU 插件分别使用不同虚拟环境；正式比较固定同一后端、精度、版本和训练协议。不要在一部分配置中切换后端后直接合并结果。安装脚本使用 CPU 版 torch，避免额外下载 CUDA 运行库；NumPy 2.3.3 和 Pillow 11.3.0 也已固定。完整传递依赖在 pilot 后保存 `pip freeze`，通过结果后再冻结环境。

原生 `0.2.0` 的 [公共 API 说明](https://github.com/google-pytorch/torch_tpu/blob/v0.2.0/docs/markdown/public_apis.md) 指定使用 `torch.accelerator.is_available/device_count/synchronize`；torch ≥2.11 时直接调用对应 `torch.tpu` 旧入口会触发内部 API 保护。原生设备为 `torch.device("tpu")`。在当前 torch 2.11 候选中，单设备 RNG 的 `torch.tpu.get_rng_state/set_rng_state` 仍属公开的实验 API，需要真实恢复测试。

## 本机连接课程平台

课程 CLI 的官方支持环境是 macOS、Linux 或 Windows WSL。以下命令在 WSL/Linux shell 执行，密钥由本人在隐藏提示中输入；不把密钥放进命令、仓库或聊天。

```bash
curl -fsSL https://34-127-166-57.sslip.io/broker/cli/install.sh | sh
# 安装完成后重新打开终端
ece661 --version
ece661 login

# 已有 SSH 公钥时跳过生成步骤；不要覆盖现有私钥
ssh-keygen -t ed25519
ece661 ssh-key add ~/.ssh/id_ed25519.pub
ece661 compute list
```

安装地址来自课程 [Getting started / ece661 command](https://ece661-26fa-tpu.github.io/#/docs/cli) 及公开 `config.js` 中的 API origin。若课程更新地址，以门户当前显示为准。

先在 [My usage / My group](https://ece661-26fa-tpu.github.io/) 确认 TPU 分配、已消费与已预留金额。未确认前仍按本组 $150 TPU 上限规划，其中 20% 留给评估与恢复，不假设 $250 已全部转入 TPU。当前在线分配说明写 12 月 20 日，而仓库课程 PPT 写 10 月 23 日后需联系 TA；这是来源差异，须核对 TA 通知，不能据网页推断本组分配已获批准。

需要首次硬件 pilot 时，明确申请短会话：

```bash
ece661 compute start --shape v6e-1 --hours 1
```

`compute start` 在预留前显示报价及余额；金额达到 $1 时要求交互确认。不要添加 `-y`。课程没有在公开 CLI 文档中列出独立 `quote`、`usage`、`upload` 或 `status` 子命令。`compute list` 查看会话，实际支出到门户读取；`--hours` 默认为 24，因此必须显式填写。

会话就绪后使用 CLI 返回的实际 SSH 主机别名。例如，将下方 `TPU_HOST` 改为实际值；不要直接复用示例编号。

```bash
TPU_HOST=ece661-your-session
ssh "$TPU_HOST"
```

CLI 注册的同一个主机别名可用于 SSH、VS Code Remote-SSH 和文件传输。如果代码尚未发布，在本机仓库根目录仅同步需要的项目文件：

```bash
ssh "$TPU_HOST" 'mkdir -p ~/ece661-project'
rsync -av src configs scripts docs pyproject.toml requirements*.txt README.md \
  "$TPU_HOST:~/ece661-project/"
```

不要传输 `.env`、API key、私钥或本机 `.git` worktree 指针。该命令只上传列出的源码和配置，不要求发布 GitHub 仓库。

## 在 VM 上安装

```bash
cd ~/ece661-project
findmnt /mnt/group
python3.11 --version
bash scripts/setup_tpu.sh --plan
bash scripts/setup_tpu.sh --install
source .venv/bin/activate
```

脚本默认 `--check`，不会自行安装；`--plan` 只显示计划。`--install` 才创建虚拟环境并安装固定依赖。检查和安装均验证实际虚拟环境的 Python 版本；在导入后端前逐项核对 torch、torchvision、TPU 插件、libtpu、NumPy 和 Pillow 的固定版本，版本漂移会报错。脚本验证 `/mnt/group` 已挂载且可写，并执行一个 float32 矩阵乘法和反向传播；该检查通过也不代表 ResNet pilot 已通过。已安装环境可用 `bash scripts/setup_tpu.sh --check` 重新探测。

若镜像只有 Python 3.12，使用 `PYTHON_BIN=python3.12 bash scripts/setup_tpu.sh --install`。若两者都不存在，先与 TA 核对镜像和可用 Python；不要修改系统 Python 或盲目升级预装后端。

确实需要测试旧 XLA 候选时，在单独环境中操作：

```bash
ECE661_VENV="$PWD/.venv-xla" bash scripts/setup_tpu.sh --backend xla --install
source .venv-xla/bin/activate
export PJRT_DEVICE=TPU
```

XLA 使用 PJRT；不设置旧的 XRT 配置。原生 TorchTPU 不需要 `PJRT_DEVICE`。任何兼容性修订都记录原因，先完成统一 pilot，再固定正式实验版本。

## 兼容性与训练 pilot

激活所选环境后先做 CPU 对照的兼容性检查，再做短训练：

```bash
mkdir -p /mnt/group/ece661/environments
python -m pip freeze > /mnt/group/ece661/environments/requirements-resolved.txt
python -m ece661.pilot --backend torchtpu \
  --output /mnt/group/ece661/pilots/compatibility.json

python -m ece661.train --config configs/baseline.json --backend torchtpu \
  --output-root /mnt/group/ece661/runs \
  --data-root /mnt/group/ece661/data \
  --split-path /mnt/group/ece661/splits/cifar10_s661.npz \
  --name baseline_tpu_pilot --epochs 2 \
  --max-train-batches 5 --max-val-batches 2 --download
```

兼容性入口比较基线和旋转目标的 CPU/TPU 输出及输入梯度。短训练检查下载、划分、优化器、固定 batch 形状、日志与检查点；限制 batch 的结果必须标为 pilot，不能报告为完整 CIFAR-10 验证准确率。旋转短训练采用同样设置，换用对应 rotation 配置，并使用独立运行名。长一点的 pilot 才能观察学习趋势；少量随机数据步数不能证明收敛。

首次真实 CIFAR-10 pilot 的下载、校验和解压可能明显慢于少量训练步数。先确认数据已保存在 `/mnt/group/ece661/data`，后续会话复用该副本；记录下载准备时间，并与模型首步编译、稳定训练耗时分开。合成数据兼容性检查不包含这段等待时间，也不能代替真实数据 pilot。

硬件通过前至少核对：

1. 输出及输入梯度误差是否通过，CPU 与 TPU 均使用相同 float32 设置。
2. 基线和旋转能否完成训练、验证和下一 epoch，额外旋转计算已计入耗时。
3. epoch 边界保存后恢复，模型、SGD momentum、随机状态、学习率和数据顺序是否一致。
4. 首步启动/编译与后续稳定步耗时；完整 epoch 的训练、验证、保存耗时；不要把异步提交时间当执行时间。
5. 门户的会话 ID、报价、实际开始/结束时间、预留与实际消费；估算九个必要配置和评估是否在训练预算内。

正式训练删除 pilot 的 batch 限制，恢复配置的 160 epochs；学习率在第 80、120 个 epoch 开始时降低，训练数据固定 45,000/5,000 分层划分。下载及训练阶段只使用官方训练部分；独立测试集留到验证集选优后。检查点、划分、配置与原始日志保存在 `/mnt/group/ece661/`，不要写到会话即将销毁的工作磁盘。

## 结束会话

确认 `/mnt/group` 上的文件已写入，退出 SSH，在本机执行：

```bash
ece661 compute list
ece661 compute stop SESSION_ID
```

将 `SESSION_ID` 换为本次实际 ID，随后查看门户实际用量。课程会删除超时 VM 及其系统磁盘；空闲清理阈值为 30 分钟，启动后前 15 分钟为保护期。不要把空闲清理当作及时停止会话的替代。

## 验证状态与来源

当前已经核对公开课程 CLI 文档、TorchTPU `v0.2.0` 源码 API、发布 wheel 依赖和 torchvision 依赖关系。未登录课程账户，未查询本组余额，未创建 TPU，会话安装与硬件 pilot 尚未执行。CPU 测试状态以仓库实际验证记录为准。

- [课程 compute portal](https://ece661-26fa-tpu.github.io/#/docs/tpu)
- [课程 CLI 文档](https://ece661-26fa-tpu.github.io/#/docs/cli)
- [TorchTPU 项目与安装说明](https://github.com/google-pytorch/torch_tpu)
- [TorchTPU v0.2.0 依赖](https://github.com/google-pytorch/torch_tpu/blob/v0.2.0/pyproject.toml)
- [TorchTPU v0.2.0 公共 API](https://github.com/google-pytorch/torch_tpu/blob/v0.2.0/docs/markdown/public_apis.md)
- [TorchTPU 0.2.0 发布](https://pypi.org/project/torch-tpu/0.2.0/)
- [torchvision 0.26.0 发布](https://pypi.org/project/torchvision/0.26.0/)
- [旧 XLA 2.9.0 安装说明](https://pypi.org/project/torch-xla/2.9.0/)
