# CIFAR-10 上 ResNet-20 的正则化与鲁棒性研究

**ECE 661 2026 年秋季 | 课程项目计划书 | 选题 3**  
**小组成员：** Chaofan Xu、Jianqi Feng、Kaixiang Yao

## 1 我们想做什么

我们将以 ResNet-20 为骨干网络，在 CIFAR-10 上比较 Cutout、Mixup 和旋转预测辅助任务。我们希望研究：这些方法对干净图像（未施加扰动）的准确率提升，能否延伸到损坏图像和对抗样本，以及所得收益与训练成本之间的关系。本项目将使用课程提供的 TPU 额度，完成选题 3 的全部基本要求，并以题目列出的 FGSM 实验满足三人组的扩展要求。

## 2 现有方法如何解决问题

标准 ResNet-20 分类器 [1] 使用交叉熵损失、随机裁剪和水平翻转。Cutout [2] 随机遮挡方形区域，促使模型利用多种视觉线索进行预测；Mixup [3] 对图像和标签同时插值，促使模型在样本之间产生更平滑的预测。Hendrycks 等人 [4] 联合训练分类器和旋转预测头，以改善特征表示。我们的工作将对这些方法及其组合进行受控比较，分析干净图像准确率与鲁棒性表现不一致的情况。

## 3 我们准备怎么做 为什么可能有效

**统一实验设置。** 采用适用于 CIFAR 的 ResNet-20，将训练集固定分层划分为 45,000 个训练样本和 5,000 个验证样本；官方 10,000 个测试样本仅在模型选择完成后使用。各实验统一采用归一化、随机裁剪和翻转，总有效批大小为 128，使用 SGD 训练 160 轮，动量为 0.9，权重衰减为 0.0001。初始学习率为 0.1，在第 80、120 轮分别缩小至原来的十分之一。通过课程 ece661 CLI [7] 使用单芯片 v6e-1 TPU，并选用兼容的 PyTorch TPU 后端 [8]。先对基线和旋转任务试运行，核对算子支持、耗时和收敛情况，再固定统一实验设置与软件版本。

**方法与有限消融。** 首先使用同一随机种子训练 9 个配置。每种单独方法比较两个超参数设置；组合实验直接使用各单项在验证集上选出的设置，不另做参数搜索。

| 实验配置 | 比较内容 |
|---|---|
| 交叉熵基线 | 仅使用标准数据增强 |
| Cutout | 每张图使用一个方形遮挡，填充值为通道均值；边长为 8 或 16 像素 |
| Mixup | 混合系数采样自 Beta(α, α)；α 取 0.2 或 1.0 |
| 旋转辅助任务 | 旋转损失权重取 0.1 或 0.5 |
| Cutout + Mixup | 先进行 Cutout，再对图像和标签插值 |
| Cutout + 旋转任务 | 在 Cutout 分类器上增加旋转预测目标 |

Mixup 的输入插值与两个标签的加权交叉熵使用同一个混合系数。旋转任务采用共享骨干网络，连接 10 类分类头和预测 0、90、180、270 度的四类旋转头。训练目标由未旋转增强图像上的分类交叉熵，以及四个方向旋转损失均值的加权项组成；分类推理时移除旋转头。旋转任务增加的前向与反向计算将计入训练耗时。

**鲁棒性评估。** 保留基线、三种单项方法各自在验证集上选出的配置，以及两个组合，共 6 个模型。使用 imagecorruptions 的现有实现 [5]，施加高斯噪声、散粒噪声、脉冲噪声、亮度变化和对比度变化，每种损坏测试 1 至 5 档强度。所有模型使用相同的损坏测试图像和随机种子。FGSM 扩展实验 [6] 使用各模型自身的白盒梯度，扰动上限 ε 取 0、1/255、2/255、4/255、8/255。扰动在原始 [0,1] 像素空间施加，归一化放在被攻击模型内部，最终像素裁剪至 [0,1]。分类头采用评估模式，同时保留攻击所需的输入梯度计算。

## 4 有哪些风险 如何安排资源

**资源与预算。** 小组共享 250 美元额度，默认分配为 Gemini 100 美元、TPU 150 美元。实验不依赖 Gemini 调用，因此建议将分配调整为 TPU 最高 250 美元、Gemini 0 美元，具体受既有消费和平台确认约束；确认前仍以默认 150 美元 TPU 额度为上限规划。已确认 TPU 额度中的 20% 将预留用于评估与故障恢复。

**成本控制。** 根据 CLI 报价和平台用量记录，通过试运行估算启动、编译、训练和评估成本。优先完成 9 个配置及全部必要评估。若预算允许，再为基线、最佳单项方法和最佳组合各增加两个随机种子，完整训练总次数最多为 15 次。若向 TA 申请额外额度，将提供基于实测的需求说明。每次使用较短会话，用完及时停止；检查点、配置和日志保存在持久共享目录 /mnt/group [7]。

**兼容性与研究风险。** 试运行时对照 CPU 检查输出和输入梯度，并在 TA 支持下解决后端问题。训练保持批次形状稳定，在 CPU 上生成损坏图像，各方法使用一致的数值精度，FGSM 梯度使用 float32。即使没有取得性能提升，也将如实报告；测试结果不用于选择模型。

## 5 需要多长时间

| 日期（2026 年） | 阶段目标 |
|---|---|
| 10月27日至11月2日 | 确认额度分配；在 TPU 上试跑基线和旋转任务；固定实验设置 |
| 11月3日至9日 | 实现并验证三种单独方法 |
| 11月10日至16日 | 完成初始比较和组合实验；准备可选的 TA 中期交流 |
| 11月17日至23日 | 完成五种损坏评估和 FGSM 扩展 |
| 11月24日至30日 | 在预算允许时重复种子实验；分析准确率、鲁棒性和 TPU 成本 |
| 12月1日至11日 | 完成海报和报告；12 月 9 日展示，12 月 11 日提交报告 |

## 6 如何判断项目成功

验收标准是可复现地完成所有要求的比较。我们将报告学习曲线、超参数影响、干净测试集准确率、每种损坏及各档强度下的准确率、25 种损坏条件的非加权平均准确率，以及 FGSM 准确率随 ε 的变化。重复实验报告均值和标准差，单随机种子结果明确标注。结合运行时长和平台用量，分析准确率与成本的权衡。交付物包括代码、配置、随机种子、数据划分索引、检查点、结果、海报和最终报告。FGSM 结论仅适用于实际测试的单步攻击。

## 成员分工

| 成员 | 主要职责 |
|---|---|
| Chaofan Xu | TPU 环境与共享训练管线；基线和 Cutout；损坏图像评估 |
| Jianqi Feng | Mixup 和 Cutout + Mixup；预算与运行记录；种子重复和统计分析 |
| Kaixiang Yao | 旋转头和 Cutout + 旋转任务；TPU 梯度核对及 FGSM 评估 |

所有成员共同复核实现、分析结果、撰写各自负责的部分，并参加海报展示与问答。

## AI 使用披露

我们使用生成式 AI 辅助本计划书的规划、起草与修改，包括项目时间线的设计。作者对最终提交的内容负责。

## 参考文献

[1] K. He, X. Zhang, S. Ren, and J. Sun. Deep Residual Learning for Image Recognition. CVPR, 2016. https://arxiv.org/abs/1512.03385

[2] T. DeVries and G. W. Taylor. Improved Regularization of Convolutional Neural Networks with Cutout. 2017. https://arxiv.org/abs/1708.04552

[3] H. Zhang, M. Cisse, Y. N. Dauphin, and D. Lopez-Paz. mixup: Beyond Empirical Risk Minimization. ICLR, 2018. https://arxiv.org/abs/1710.09412

[4] D. Hendrycks, M. Mazeika, S. Kadavath, and D. Song. Using Self-Supervised Learning Can Improve Model Robustness and Uncertainty. NeurIPS, 2019. https://arxiv.org/abs/1906.12340

[5] Imagecorruptions authors. imagecorruptions software repository. https://github.com/bethgelab/imagecorruptions

[6] I. J. Goodfellow, J. Shlens, and C. Szegedy. Explaining and Harnessing Adversarial Examples. ICLR, 2015. https://arxiv.org/abs/1412.6572

[7] ECE 661 Teaching Team. Course compute portal and TPU documentation. https://ece661-26fa-tpu.github.io/

[8] Google Cloud. PyTorch on Cloud TPU. https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu
