# SDALR 论文代码对照解读（表格版）

## 使用方式
- 左列先看论文在讲什么，右列直接跳到函数与关键变量。
- 本文件为全新文件，不覆盖原有文档。

## 总览映射

| 论文模块 | 论文要点（左） | 代码锚点（右） |
|---|---|---|
| Section 3.3 源域预训练 | 在源域有标签数据上做监督训练，得到可迁移初始模型参数。 | `SDALR-main/src_pretrain_RES_PU.py:21` `train_source` |
| Section 3.4 目标域适配 | 目标域无标签，基于伪标签可靠性进行分流训练。 | `SDALR-main/tar_adaptation_RES_PU.py:24` `obtain_label`; `SDALR-main/tar_adaptation_RES_PU.py:112` `train_target` |
| Eq.(2)-(7) 伪标签机制 | 多视角预测 + 原型迭代细化 + 一致性投票，低可靠样本标记为 `-1`。 | `SDALR-main/tar_adaptation_RES_PU.py:24` `obtain_label`; `SDALR-main/tools.py:514` `process_inputs`; `SDALR-main/tools.py:536` `check_columns` |
| 联合损失优化 | 可靠样本分类监督 + 信息最大化 + 聚合分离约束共同优化。 | `SDALR-main/tar_adaptation_RES_PU.py:112` `train_target`; `SDALR-main/loss.py:5` `Entropy`; `SDALR-main/loss.py:12` `CrossEntropyLabelSmooth` |

## A. 源域预训练（Section 3.3）

| 论文要点（左） | 代码锚点（右） |
|---|---|
| 初始化网络并配置分组学习率。 | `SDALR-main/src_pretrain_RES_PU.py:21` `tools.read_model(args)`；参数组 `param_group` |
| 源域监督主损失是分类交叉熵。 | `SDALR-main/src_pretrain_RES_PU.py:60` `outputs_source = networks[-1](feature_src)`；`CrossEntropyLoss` |
| 代码额外叠加混合训练增强鲁棒性。 | `SDALR-main/src_pretrain_RES_PU.py:53` `mix_classifier_losss = mix_train(...)` |
| 每隔一定迭代评估验证集并保存最佳权重。 | `SDALR-main/src_pretrain_RES_PU.py:88` 到 `SDALR-main/src_pretrain_RES_PU.py:110` |
| 训练结束在测试集上报告结果并记录类别精度。 | `SDALR-main/src_pretrain_RES_PU.py:118` 到 `SDALR-main/src_pretrain_RES_PU.py:143` |

## B. 伪标签生成与可靠性划分（Section 3.4.1, Eq.(2)-(7)）

| 论文要点（左） | 代码锚点（右） |
|---|---|
| 对同一样本做多视角变换，形成多组预测。 | `SDALR-main/tar_adaptation_RES_PU.py:25` `process_type = ["reverse", "mask", "shift", "none"]` |
| 变换具体实现：翻转、遮挡、平移。 | `SDALR-main/tools.py:514` `process_inputs` |
| 用 softmax 作为软分配，计算类原型。 | `SDALR-main/tar_adaptation_RES_PU.py:54` `initc = aff_bank.T.dot(NP_fea_bank) / ...` |
| 用样本到原型的距离更新伪标签。 | `SDALR-main/tar_adaptation_RES_PU.py:56` `dd = cdist(...)`; `argmin` |
| 距离超过阈值视为低可靠，保留软分配参与下一轮。 | `SDALR-main/tar_adaptation_RES_PU.py:63` 到 `SDALR-main/tar_adaptation_RES_PU.py:66` |
| 最终低可靠样本置为 `-1`。 | `SDALR-main/tar_adaptation_RES_PU.py:69` |
| 多视角结果按列投票融合。 | `SDALR-main/tar_adaptation_RES_PU.py:72` `tools.check_columns(prediction_bank)`；`SDALR-main/tools.py:536` |
| 为类别平衡进行补样扩充。 | `SDALR-main/tar_adaptation_RES_PU.py:74`; `SDALR-main/text.py:13` `kk(...)` |

## C. 目标域训练主循环（Section 3.4.2-3.4.6）

| 论文要点（左） | 代码锚点（右） |
|---|---|
| 先加载源模型参数，作为目标域适配起点。 | `SDALR-main/tools.py:449` `read_model(args, model_path=...)` |
| 按间隔刷新伪标签缓存，而不是每个 batch 刷新。 | `SDALR-main/tar_adaptation_RES_PU.py:167` 到 `SDALR-main/tar_adaptation_RES_PU.py:170` |
| 使用 `non_mask` 将样本分为可靠与不可靠两组。 | `SDALR-main/tar_adaptation_RES_PU.py:180` |
| 可靠样本使用伪标签监督分类损失。 | `SDALR-main/tar_adaptation_RES_PU.py:191` 到 `SDALR-main/tar_adaptation_RES_PU.py:201` |
| 不可靠样本不做伪标签监督，改走熵相关约束。 | `SDALR-main/tar_adaptation_RES_PU.py:223` 到 `SDALR-main/tar_adaptation_RES_PU.py:236` |
| 聚合分离约束用于特征结构优化（AaD）。 | `SDALR-main/tar_adaptation_RES_PU.py:206` 到 `SDALR-main/tar_adaptation_RES_PU.py:221` |
| 最终联合损失统一反传更新。 | `SDALR-main/tar_adaptation_RES_PU.py:241` 到 `SDALR-main/tar_adaptation_RES_PU.py:245` |

## D. 损失函数对应

| 论文要点（左） | 代码锚点（右） |
|---|---|
| 熵项定义用于信息最大化相关目标。 | `SDALR-main/loss.py:5` `Entropy(input_)` |
| 标签平滑 CE 用于提高伪标签监督稳定性。 | `SDALR-main/loss.py:12` `CrossEntropyLabelSmooth` |
| 源域/目标域中都可叠加 mix 训练项。 | `SDALR-main/tools.py` 中 `mix_train` 类（在预训练与适配脚本中调用） |

## E. 阅读顺序建议

| 目标 | 推荐阅读路径 |
|---|---|
| 快速理解论文如何落地 | 先看本文件“总览映射” -> `train_target` -> 回看 `obtain_label` |
| 重点核对 Eq.(2)-(7) | 先看 `obtain_label`（24行）-> `process_inputs`（514行）-> `check_columns`（536行） |
| 重点核对联合损失 | 直接看 `train_target` 中 `classifier_loss`、`add_loss`、`entropy_loss` 和 `final_loss` |

## 代码锚点清单（便于检索）
- `SDALR-main/src_pretrain_RES_PU.py:21` `train_source`
- `SDALR-main/tar_adaptation_RES_PU.py:24` `obtain_label`
- `SDALR-main/tar_adaptation_RES_PU.py:112` `train_target`
- `SDALR-main/loss.py:5` `Entropy`
- `SDALR-main/loss.py:12` `CrossEntropyLabelSmooth`
- `SDALR-main/tools.py:449` `read_model`
- `SDALR-main/tools.py:514` `process_inputs`
- `SDALR-main/tools.py:536` `check_columns`
- `SDALR-main/tools.py:567` `obtain_bank`
- `SDALR-main/text.py:13` `kk`
