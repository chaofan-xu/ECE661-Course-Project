# ECE 661 Course Project 协作指南

本文件适用于当前仓库及其子目录，供后续编写代码、运行实验和准备提交材料时使用。以下内容根据本地课程资料和中英文 proposal 整理，核对日期为 2026-10-26；计划不代表已完成的实验或已获批准的资源。

## 1. 项目与资料入口

- 课程：ECE 661，Fall 2026；选题 3：Improved Regularization of Convolutional Neural Networks。
- 项目名称：Regularization and Robustness of ResNet 20 on CIFAR 10。
- 成员：Chaofan Xu、Jianqi Feng、Kaixiang Yao。
- 核心问题：比较 Cutout、Mixup、旋转预测辅助任务及其组合，研究干净准确率的收益是否延伸到损坏图像和对抗样本，并衡量训练成本。
- 当前仓库已新增 `src/ece661/` 共享训练管线、固定依赖、`configs/` 与 `tests/`。安装、训练、恢复和验证入口见 `README.md`；TPU 操作见 `docs/TPU_SETUP.md`，实际验证状态见 `docs/VALIDATION.md`。代码存在不代表 TPU 已验证或正式实验已完成。

| 来源 | 使用范围 |
|---|---|
| `Proposal/Project3_Proposal.md` | 完整英文方案、实验协议、预算、时间线、分工和参考文献 |
| `Proposal/Project3_Proposal_ZH.md` | 对应中文方案；修改方案时同步核对两种语言 |
| `2026FA_Project_List_Presentation.pdf` | 课程介绍 PPT 的 PDF 版本，共 32 页；第 2-10 页为通用要求，第 19 页为选题 3 |
| `ECE661 Project Guidelines-26FA.pdf` | 共 5 页；交付格式、评分、展示与互评要求 |
| `ECE661 Project Topic List-26FA.pdf` | 第 1 页为通用约束，第 4 页为选题 3 的基本要求和扩展 |

课程资料界定交付要求，proposal 界定本组已规划的实现。区分课程硬性要求、本组承诺和预算允许时才做的工作；遇到差异时保留来源并核对，不擅自降低要求。后续 Canvas/TA 的明确更新应记录并同步到本文件。本文件没有在线验证课程通知或计算平台状态。

## 2. 课程必须覆盖的工作

1. 在 CIFAR-10 上训练交叉熵 ResNet-20 基线。
2. 分别实现 Cutout、Mixup、旋转辅助预测，比较关键超参数及其对准确率的影响。
3. 比较各方法的测试准确率、组合收益及最终达到的最佳准确率；所有模型和超参数选择均使用验证集。
4. 从现有实现中选择 5 种损坏，比较模型在损坏 CIFAR-10 测试集上的表现，并解释最佳和最差方法。
5. 三人组必须完成至少一项题目中的 Optional Requirement。本组已选择不同 epsilon 的白盒 FGSM，属于本项目必要范围。

不得用大规模超参数搜索代替有解释的扩展；改变基本要求需与 TA 协调并反映在 proposal 中。遵守 Duke Community Standard 和负责任研究要求，不复用其他课程或已发表工作的完全相同项目。

## 3. 统一训练协议

以下均为 proposal 中的计划；先完成基线与旋转任务 pilot，再固定后端、软件版本和共享协议。必要调整须记录原因，并保持比较公平。

| 项目 | 计划设置 |
|---|---|
| 数据集与模型 | CIFAR-10；CIFAR 风格 ResNet-20 |
| 数据划分 | 固定分层划分 45,000 train / 5,000 validation；官方 10,000 test 保持独立 |
| 共享预处理 | 归一化、随机裁剪、水平翻转；各方法保持一致 |
| 有效总 batch size | 128 |
| 优化器 | SGD；momentum 0.9；weight decay 0.0001 |
| 训练长度 | 160 epochs |
| 学习率 | 初始 0.1；第 80、120 epoch 各降低至原来的十分之一 |
| 计算平台 | 课程 `ece661` CLI；单芯片 v6e-1 TPU；TorchTPU 候选后端，另有独立 XLA 兼容入口，均待硬件 pilot |

- 固定并保存随机种子、分层划分索引、完整配置和软件版本。
- 测试集仅在模型选择完成后使用；不得以 clean、corruption 或 FGSM 测试结果调参或选择配置。
- 所有方法保持一致数值精度；保持 TPU batch 形状稳定，在 CPU 上生成损坏图像。
- Pilot 对照 CPU 检查输出及输入梯度，验证算子支持、耗时和收敛，再开展正式训练。

## 4. 方法与实验矩阵

初轮使用同一共享种子完成 **9 个配置**：1 个基线、三种单项各 2 个设置、2 个组合。组合直接采用单项验证集选出的参数，不再搜索。

| 方法 | 设置与实现约束 |
|---|---|
| Baseline | 标准增强与分类交叉熵 |
| Cutout | 每张图一个方形 mask；通道均值填充；边长 8 或 16 像素 |
| Mixup | lambda 采样自 Beta(alpha, alpha)；alpha 为 0.2 或 1.0；输入插值和两个标签的加权交叉熵使用同一 lambda |
| Rotation | 共享 backbone，10 类分类头和 4 类旋转头；旋转角度 0、90、180、270 度；旋转损失权重 0.1 或 0.5 |
| Cutout + Mixup | 先 Cutout，再做图像与标签插值 |
| Cutout + Rotation | 在 Cutout 分类器上增加相同的旋转辅助目标 |

旋转目标为：未旋转增强图像的分类交叉熵，加上加权的四种方向旋转损失均值。分类推理时移除旋转头；额外旋转前向与反向计算均计入训练耗时。不要把该方法替换成仅预测旋转、不训练分类器的独立 RotNet。

预算允许时，为基线、最佳单项、最佳组合各增加两个种子，最多 **15 次完整训练**。额外种子是条件性计划，不能挤占必要配置及评估预算。

## 5. 鲁棒性评估与结果要求

评估保留 **6 个模型**：基线、每种单项在验证集上选出的配置，以及两个组合。

### 损坏图像

- 使用 `imagecorruptions` 的现有实现。
- 固定 5 种损坏：Gaussian noise、shot noise、impulse noise、brightness、contrast。
- 每种使用 severity 1-5，共 25 种条件；所有模型使用完全相同的损坏测试图像和随机种子。
- 报告每种损坏、每档强度的准确率，以及 25 种条件的非加权平均准确率。

### FGSM

- 各模型分别使用自身白盒梯度生成单步攻击，epsilon 为 `0, 1/255, 2/255, 4/255, 8/255`。
- 在原始 `[0,1]` 像素空间施加、约束扰动，归一化放在被攻击模型内部，最终图像裁剪至 `[0,1]`。
- 分类模型使用 evaluation mode，但攻击生成必须保留输入梯度；FGSM 梯度使用 float32。
- 报告 accuracy 对 epsilon 的曲线；结论限定于实际测试的单步 FGSM，不据此宣称一般对抗鲁棒性。

### 可复现交付

- 保存代码、配置、种子、划分索引、检查点、原始结果和运行记录。
- 报告学习曲线、超参数影响、clean test accuracy、损坏评估、FGSM 评估、运行时长和平台用量。
- 重复实验给出均值和标准差；只有单种子的结果明确标注，不伪造方差。
- 区分验证集选优和最终测试比较；如实报告负面结果以及干净准确率与鲁棒性不一致的情况。
- 成功标准是完整、可复现地完成比较，不预设所有正则化都必须提升性能。

## 6. 资源与预算

- 小组共享总额度为 250 美元。Proposal 记录的默认分配为 Gemini 100 美元、TPU 150 美元。
- 实验不需要 Gemini 调用；计划争取 TPU 最高 250 美元、Gemini 0 美元，但尚不能视为获批。
- 在平台确认调整和已有消费前，按 TPU **150 美元上限**规划；已确认 TPU 额度的 **20%** 预留给评估和故障恢复。
- PPT 规定额度分配以 10 美元为步长，10 月 23 日后调整需联系 TA；不能仅凭 proposal 假设额度已转移。
- Pilot 结合 CLI 报价和平台用量，记录启动、编译、训练、评估成本；TA 额外额度申请需要实测依据。
- 优先完成 9 个配置及全部必要评估，再考虑重复种子；使用短会话，用完停止。
- TPU 上的检查点、配置和日志保存到持久共享目录 `/mnt/group`。
- 课程平台入口：<https://ece661-26fa-tpu.github.io/>；实际后端版本、额度和操作方式须在执行时核实。

## 7. 日期与交付格式

以下日期均为 **2026 年**，时间按课程所在地 America/New_York 理解；如 Canvas 后续更新，以明确通知为准。

| 日期 | 要求或本组里程碑 |
|---|---|
| 10 月 20 日 | 课程要求在 Canvas People -> Project Group 注册小组；此日期不代表已完成注册 |
| 10 月 26 日 23:59 | Proposal 截止；硬性截止，不能使用 late days |
| 10 月 27 日至 11 月 2 日 | 确认预算，完成基线/旋转 TPU pilot，固定协议 |
| 11 月 3-9 日 | 实现并验证三个单项方法 |
| 11 月 10-16 日 | 完成初轮及组合实验；11 月 16 日为可选 TA 中期交流节点 |
| 11 月 17-23 日 | 五种损坏评估及 FGSM |
| 11 月 24-30 日 | 预算允许时补种子，分析准确率、鲁棒性和成本 |
| 12 月 1-11 日 | 完成海报、报告和展示准备 |
| 12 月 9 日 13:00-16:00 | 必须线下参加海报展示、演讲与问答 |
| 12 月 11 日 23:59 | 最终报告截止 |

- **Proposal**：基本信息、清晰且均衡的分工，按 Heilmeier Catechism 六问组织：目标、现状、方法及理由、风险、时间线、成功标准。课程未规定特定格式或页数；不要把先前导出 PDF 的页数当作课程限制。
- **Poster**：提交 PDF，使用课程 ECE661 Poster Template，并带纸质版参加展示。重点包括动机与贡献、方法、支撑主张的实验、结论；消融讨论与重要参考文献可补充。
- **Presentation**：暂预计每组约 10 分钟，其中演讲 6 分钟、Q&A 3.5 分钟、切换 0.5 分钟；最终安排待课程通知。所有成员均应参与展示。
- **Report**：通过 Canvas 提交 PDF，使用课程 Paper template；建议 LaTeX。正文最多 6 页，参考文献及单独的 AI 披露章节不计入页数。包含 abstract、introduction、related works、methodology、experiments、conclusion；详细补充材料可单独提交。
- 课程强烈建议提交支撑报告的代码，可提供带开源 LICENSE 的 GitHub 仓库；当前请求不代表授权发布仓库或自动选择许可证。
- 每位同学至少交流并评价 3 张海报，提交评价表；每组参与最佳海报投票，并写 3 句说明，涵盖海报内容及其优点/获选理由。

## 8. 评分与成员分工

成绩权重：proposal 10%，poster 15%，presentation 15%，Q&A 20%，final report 40%。课程使用 1/3/6/8/10 档评分。展示成绩组内相同，Q&A 按个人理解与回答单独评分；每个人都应理解全流程及自己的贡献。

| 成员 | 主要职责 |
|---|---|
| Chaofan Xu | TPU 环境与共享训练管线；基线、Cutout；损坏评估 |
| Jianqi Feng | Mixup、Cutout + Mixup；预算和运行跟踪；重复种子与统计 |
| Kaixiang Yao | 旋转头、Cutout + Rotation；TPU 梯度核对与 FGSM |

所有成员共同复核实现、解释结果、撰写对应部分并参与展示和问答；报告需写清实际贡献。高分重点是技术正确、分析充分、组织清楚及有依据的洞见，不只是最高准确率。互评表可获得 Q&A 加分；最佳海报评选前 10%/30% 分别有项目 3%/1% 加分，具体按课程评分执行。

## 9. 写作、AI 披露与仓库约定

- 中英文 proposal 保持事实、数字、日期、分工和披露一致；英文成员名使用上述拼写。
- 保留已有参考文献和来源归属；实现时明确区分复用代码、课程基线和本组修改，不编造结果、引用或已完成的检查。
- 最终报告必须单列 AI 使用披露章节，作者对提交内容负责。披露应反映实际使用；不能把未来的代码辅助等用途自动套用为仅限 proposal 的历史披露。
- 当前 proposal 的 AI 披露只涵盖规划、起草、修改及时间线设计，不擅自加入文献搜索、实验实现或“已经完成审核”等未经证实的贡献。英文现有文本为：

  > We used generative AI to assist with planning, drafting, and revising this proposal, including the design of the project timeline. The authors take responsibility for the final submitted content.

- 修改或导出 PDF 时同时检查文本内容和页面渲染，核对作者、数字、章节、引用与边界；避免孤立参考文献、裁切和不必要的强制分页。
- 仓库根目录已初始化 Git，初始分支为 `main`；不得在 `Proposal/` 再创建嵌套仓库。
- 遵守当前 `.gitignore`：API key、`.env`、密钥、Git 备份、虚拟环境及缓存不应提交。当前三份课程 PDF（包括课程介绍演示 PDF）均纳入版本管理，作为可随仓库获取的要求来源。
- 不读取、回显或写入文档中的真实 API key；代码通过本地环境变量或受忽略的配置读取，不硬编码。提交前核对待提交文件和密钥忽略规则。
- 数据集、批量损坏图像、大型检查点和大量日志使用合适的外部/共享存储，避免直接纳入普通 Git 历史；仓库保留可复现配置、说明与必要汇总结果。
- 后续新增实现后，应补充真实的安装、训练、评估和验证命令；未运行的 TPU 实验或检查必须明确标为未验证。

## 10. 基础设施更新（2026-10-26）

- 已实现 CIFAR ResNet-20、模型内归一化、固定分层索引、基线/Cutout 训练、旋转目标 pilot、验证选优、epoch 边界恢复、源码/环境快照；尚未完成正式训练、Mixup、损坏评估或 FGSM。
- [Google 官方文档](https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu)（页面更新 2026-10-22）现推荐新任务采用 TorchTPU；PyTorch/XLA 文档已提示弃用。候选版本和来源记录于 TPU 指南，不能在硬件 pilot 前视为冻结环境。
- 固定 batch 的当前实现为训练 `drop_last=True`（每完整 epoch 44,928 张，随机略过 72 张），验证尾批 padding 后使用 mask，完整统计仍为 5,000 张。此实现细节需在 pilot 后核对并固定，不改变 45,000/5,000 成员划分。
- 公开门户当前分配截止说明与本地 PPT 的 10 月 23 日节点存在差异，见 TPU 指南；本次未登录账户、未确认额度，继续采用原预算约束并以 TA 明确答复为准。

## 11. 真实数据 CPU pilot 更新（2026-11-07）

- 已完成官方 CIFAR-10 Python 数据包下载，MD5 与官方一致；真实训练图像形状、每类数量和固定 45,000/5,000 分层划分已验证。
- `configs/pilot_cpu_real.json` 已在 CPU 完成两轮基线短训练：每轮最多 20 个训练 batch，验证覆盖全部 5,000 张图像。第二轮验证准确率为 16.80%，仅为单种子短训练功能检查。
- 已验证参数更新、SGD 状态及日志保存，并重新加载最佳检查点复算完整验证集，结果一致。记录见 `docs/REAL_DATA_PILOT.md` 及 `results/pilots/baseline_cpu_real_s42.json`。
- 本机多个工作树复用主检出目录被忽略的 `data/`，通过 `--data-root` 和 `--split-path` 显式指定；原始训练产物仍保存于运行工作树被忽略的 `runs/`。不要复制数据或检查点到普通 Git 历史。
- 本次没有加载官方测试分区用于建模或评估，没有启动 TPU，也未完成正式 160-epoch 实验、损坏评估或 FGSM。正式实验仍须先完成硬件 pilot 并冻结协议。

## 12. Mixup 实现与本机检查更新（2026-11-11）

- 已在 `src/ece661/objectives.py` 实现并注册 `mixup`、`cutout_mixup`，复用共享 trainer 的先 Cutout 后 Mixup 顺序；同一个 batch 级 Beta 样本与配对排列用于输入插值及双标签加权交叉熵。未修改模型、数据划分、trainer 或依赖版本。
- 已新增 `configs/mixup_alpha02.json`、`configs/mixup_alpha10.json`。`configs/cutout_mixup.json` 为待单项验证选优后填写的模板，当前两个参数为 0，配置校验会阻止启动；不得将本机功能检查使用的参数视为已选定参数。
- Python 3.12.13 与固定 CPU 依赖下 19 项 unittest 通过，包括 Mixup 损失与梯度、组合顺序、验证无混合和两种新方法的 epoch 边界恢复一致性；两种方法的合成数据命令行 smoke 已通过。当前本机验证环境为被忽略的 `.venv-check/`，具体命令和范围见 `docs/VALIDATION.md`。
- 本次未执行 Mixup 的真实 CIFAR-10 短训练、正式训练或 TPU 检查，也未使用官方测试分区。完整九配置实验、单项选优、损坏评估与 FGSM 仍待执行。

## 13. Kaixiang 实现与本地验证更新（2026-12-01）

- 基于远端 `colab_run` 的 `70d6075`，补充两档 Rotation 正式配置、待选参的组合模板、分类梯度 FGSM、完整运行证据检查、验证集选参和 PNG/SVG 绘图。复用原有 ResNet-20、四方向旋转目标和共享 trainer。
- 两种方法已完成本机 synthetic smoke 和 epoch 边界恢复检查；真实 CIFAR-10 pilot 每种两轮、每轮五个训练 batch，验证完整 5,000 张。重新加载最佳检查点复算一致；Rotation 20.08%、组合 19.54% 仅是短训练功能结果。
- 已完成 128 张验证图像上的两模型五档 FGSM 功能检查，epsilon=0 与独立 clean 结果一致。没有使用官方测试分区，没有把 pilot 作为正式实验或选参依据。原始摘要为 `results/pilots/kaixiang_cpu_validation_s42.json`。
- 用户的 Colab latest 实测 Python 3.13 / torch 2.14，缺少 XLA。新增 `scripts/setup_colab_xla.py`，在独立 Python 3.12 环境中安装 `requirements-xla.txt`；实际安装和 `pip check` 已通过。真实 TPU 梯度、测速和正式训练状态以随后保存的报告为准。
- 运行指引及当前限制见 `docs/KAIXIANG_RUNBOOK.md` 和 `notebooks/Kaixiang_Rotation_FGSM.ipynb`。团队文档提到的其余模型不在 Git 仓库中；最终选参/评估需要完整运行目录、共享划分及环境记录。不能仅凭文档路径宣称已获取模型或完成正式实验。
- 后续实测：Colab 隔离环境 32 项逻辑测试全部通过；v5e-1 真机 compatibility pilot 通过，分类 FGSM 的 baseline / rotation 梯度误差为 0.752% / 0.761%，设备随机状态恢复通过。原始报告见 `results/pilots/kaixiang_colab_xla_compatibility.json`；这仍不代表 160-epoch 正式训练或最终测试已完成。

## 14. Rotation 正式结果更新（2026-12-02）

- 用户提供的已执行 notebook 显示两组 Rotation 均完成 160 轮，报告读取 320 条逐轮记录并成功生成曲线；保存版本无未处理错误输出。
- 权重 0.1 的最佳验证准确率为 90.78%（epoch 119）；权重 0.5 为 90.98%（epoch 89）。仅依据验证集选择 0.5，官方测试集尚未评估。
- 第二组从第 37 轮检查点恢复，最终图表读取完整历史。已完成 notebook 和摘要见 `notebooks/Kaixiang_Rotation_Experiments_Completed.ipynb`、`results/rotation/`。最终模型和完整逐轮文件仍位于用户的新账号 Drive，尚未独立下载到本地核验。
- 后续使用英文、无代码注释的 `notebooks/Kaixiang_Rotation_Experiments.ipynb`；详细训练输出写日志，结果单元格统一读取累计记录。绘图子进程显式使用 `MPLBACKEND=Agg`。
- 不修改已冻结的训练源码、配置或依赖来绕过检查点恢复校验。Git 中保留小型源码归档及必要结果摘要；模型和数据继续使用 Drive。组合训练与正式 FGSM 仍需队友的完整运行目录。

## 15. Cutout + Rotation 与正式 FGSM 更新（2026-12-05）

- Cutout16 + Rotation0.5 已完成 160 epochs，最佳验证准确率 91.54%。两组自有选定模型及七个队友检查点均已实际下载并核验；九个检查点在完整 5,000 张验证图像上复现保存的准确率。Rotation0.1 的依据仍是先前已执行 notebook，不包含在本次九检查点审计中。
- 六个验证集选定模型已完成全部 10,000 张官方测试图像、五档 epsilon 的 FGSM。训练为 TPU/PyTorch-XLA 2.9，正式 FGSM 为统一 CPU/PyTorch 2.11。环境不同不意味着必须重训或 TPU 复测；报告必须如实区分训练和评估平台，不能声称已完成 TPU 2.9 最终评估。
- 原始结果、CSV、PNG/SVG、评估源码快照和验证审计见 `results/fgsm_cpu_s42/`，带输出 notebook 见 `notebooks/Kaixiang_FGSM_Completed.ipynb`。组合配置、元数据、完整逐轮记录和训练曲线见 `results/cutout_rotation/`。
- 原始 Cutout16 和 NumPy 2.3.3 重训版的最佳模型张量完全相同；本次使用重训版。此对照不代表所有包版本差异都没有影响。测试结果未用于重新选参。
- 可选 `Kaixiang_FGSM_TPU29.ipynb` 已完成本地语法、输入哈希和 CPU 替代的流程检查，尚未实际执行 TPU 复测。CPU 结果保留为已执行结果；不要把未执行 notebook 当作 TPU 实验输出。
- 历史摘要和原始记录保留当时状态；最新完成情况以本节及对应结果 README 为准。模型、数据集和划分仍通过 Drive 交付，未加入普通 Git 历史。团队损坏测试与最终报告/海报需另行汇总。

## 16. 后续 TPU 正式评估与保存核验

- 已通过 Colab CLI 接入现有 v5e-1 内核，完成六模型 PyTorch/XLA 2.9 正式 FGSM：全部 10,000 张测试图像、五档 epsilon，共 30 条结果。未重训或重新选参。
- 模型检查点、数据集及划分哈希与 CPU 评估一致；clean accuracy 全部一致，但 FGSM 最大相差 2.19 个百分点（Cutout，epsilon 2/255）。不能将两套数值混写为同一环境，也不能把差异简单视为显示舍入。设备与框架版本同时改变，此对照不能分离两者影响。
- 六模型在同一 PyTorch 2.9 环境的 CPU/TPU 梯度检查已实际执行：16 张验证图像，梯度相对 L2 差异约 0.40%-0.44%，clean prediction agreement 100%，FGSM-8 prediction agreement 93.75%-100%。这不是全测试集攻击完全等价的证明。
- 结果与曲线见 `results/fgsm_tpu29_s42/`，带输出记录见 `notebooks/Kaixiang_FGSM_TPU29_Completed.ipynb`。2026-12-06 已替换为用户下载的完整 Run all 记录：8 个代码格按顺序执行、无错误输出，包含准备环境、模型下载校验、梯度检查、表格曲线和导出。正式评估复用了已完成的六模型结果，不是新的独立重复实验；原始文件校验见 `results/fgsm_tpu29_s42/notebook_verification.json`。
- 共享目录的快捷方式可以解析到原输入，但新建结果目录未稳定保留，立即写入/读回不能证明已同步。成功评估改存当前账号自己的 `MyDrive/ECE661-FGSM`，通过 Drive 文件 ID、大小及 MD5 核验结果和 ZIP，另有本地下载备份。不要仅凭网页名称区分 Drive 允许存在的同名目录。
