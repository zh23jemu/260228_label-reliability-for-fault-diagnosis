# SDALR 论文与代码对照解读

## 1. 你这套代码整体在做什么

这份仓库实现的是一个 **Source-Free Domain Adaptation (SFDA)** 轴承故障诊断流程：

1. 在源域有标签数据上先训练一个源模型。
2. 把源模型参数拷到目标域（目标域无标签）继续训练。
3. 在目标域里用“伪标签可靠性”把样本分成可靠/不可靠两类：
   - 可靠样本：用于监督式自训练（伪标签 CE）+ 信息最大化 + 特征聚合/分离约束。
   - 不可靠样本：不做伪标签监督，而是做熵最大化，抑制错误高置信预测带来的负迁移。

对应论文：`2503.08749v1`（Source-free domain adaptation based on label reliability for cross-domain bearing fault diagnosis）。

---

## 2. 训练入口与执行顺序（先看这个最清楚）

### 2.1 源域预训练（论文 3.3）

- 入口：`SDALR-main/src_pretrain_RES_PU.py:21` 的 `train_source`
- 入口：`SDALR-main/src_pretrain_RES_JNU.py`（同构）

核心逻辑：
- 构建模型：`SDALR-main/tools.py:449` `read_model`
- 监督训练：`CrossEntropyLoss` + 可选 CutMix（`tools.mix_train`）
- 保存源模型参数：`source_1.pt/source_2.pt/source_C.pt`

对应论文：
- 源域交叉熵目标（Section 3.3, Eq.(1)）

### 2.2 目标域适配（论文 3.4）

- 入口：`SDALR-main/tar_adaptation_RES_PU.py:112` 的 `train_target`
- 入口：`SDALR-main/tar_adaptation_RES_JNU.py:125`（同构）
- 批量实验脚本：`SDALR-main/choose_s_t_PU.sh`、`SDALR-main/choose_s_t_JNU.sh`

单次目标域迭代逻辑：
1. 周期性刷新伪标签（`obtain_label`）。
2. 过滤 `-1`（不可靠）样本，不进入伪标签 CE。
3. 计算三大损失并求和：
   - `combined_loss`（伪标签监督相关）
   - `entropy_loss`（可靠/不可靠分流熵项）
   - `add_loss`（特征聚合/分离，AaD）
4. `final_loss` 反向传播更新目标模型。

---

## 3. 论文模块 与 代码模块逐项对应

## 3.1 伪标签生成与可靠性划分（论文 3.4.1, Eq.(2)-(7)）

代码位置：
- `SDALR-main/tar_adaptation_RES_PU.py:24` `obtain_label`
- `SDALR-main/tools.py:567` `obtain_bank`
- `SDALR-main/tools.py:536` `check_columns`

### 对应关系

1. **数据增强（Eq.(2)）**
- 论文说：对每个目标样本做多种增强再预测。
- 代码：`process_type = ["reverse", "mask", "shift", "none"]`
  - `reverse` 翻转
  - `mask` 随机置零
  - `shift` 循环位移
  - `none` 原样

2. **原型计算 + 距离筛选（Eq.(3)-(5)）**
- 代码在 `obtain_label`：
  - 从 `score_bank` 与 `fea_bank` 算类别原型 `initc`
  - `cdist(..., args.distance)` 计算样本到原型距离
  - `min_distance > threshold` 的样本标记为不可靠

3. **投票融合（Eq.(6)-(7)）**
- 代码：`prediction_bank[i] = now_predictions`
- 聚合：`tools.check_columns(prediction_bank)`
  - 多数票通过 -> 伪标签
  - 无多数 -> `-1`（不可靠）

4. **类别平衡补样（论文算法中的 additional samples）**
- 代码：`SDALR-main/text.py:13` `kk`
- 逻辑：对少样本类别做随机增强补样，缓解伪标签类别不均衡。

---

## 3.2 可靠样本监督与信息最大化（论文 3.4.4 + SHOT 风格）

代码位置：
- `SDALR-main/tar_adaptation_RES_PU.py` 中 `train_target`

对应项：

1. **伪标签监督 CE（可靠样本）**
- 代码：`classifier_loss = CrossEntropyLabelSmooth(...)(outputs_test[non_mask], labels_test[non_mask])`
- `non_mask = mem_label[tar_idx] != -1`
- 权重参数：`--cls_par`

2. **信息最大化项（IM）**
- 代码中的实现形式：
  - 可靠样本熵：`entropy_mask`
  - 不可靠样本熵：`entropy_non_mask`
  - 全局类别平衡：`softmax_log_term`
  - 组合：`entropy_loss = entropy_mask - entropy_non_mask - softmax_log_term`
- 权重参数：`--ent_par`

说明：
- 代码把“可靠最小熵 + 全局多样性 + 不可靠处理”组合在一个 `entropy_loss` 里实现，和论文中的分项符号写法是同一思想的工程化版本。

---

## 3.3 不可靠样本熵最大化（论文 3.4.3, Eq.(10)）

代码位置：
- `train_target` 中 `entropy_non_mask = loss.Entropy(softmax_out[~non_mask]).mean()`

对应关系：
- 论文：不可靠样本应避免被强行推向错误高置信类别。
- 代码：不可靠样本不进 CE，通过熵项参与优化，降低分类偏置与负迁移影响。

---

## 3.4 特征聚合/分离约束（论文 3.4.5, Eq.(14), AaD）

代码位置：
- `SDALR-main/tar_adaptation_RES_PU.py` `train_target` 的 `add_loss` 段

实现细节：
1. 只使用可靠样本（`labels_test != -1`）。
2. 同标签样本对 -> 相似度求和 -> 负号成“聚合损失”。
3. 异标签样本对 -> 相似度求和 -> 作为“分离项”。
4. 最终：
   - `add_loss = (feature_loss + args.K * neg_pred_loss) * args.aad_par`

参数映射：
- 论文中背景抑制系数 `beta` -> 代码中的 `--K`（默认 0.6）
- AaD 权重 -> `--aad_par`

---

## 3.5 总目标函数（论文 3.4.6, Eq.(15)）

代码位置：
- `final_loss = combined_loss + add_loss + entropy_loss`

对应关系：
- `combined_loss`：可靠样本伪标签监督（含可选 mix）
- `add_loss`：特征聚合/分离
- `entropy_loss`：可靠/不可靠熵与全局类别多样性

这就是论文“联合优化”的落地代码版本。

---

## 4. 网络结构在论文里对应什么

代码位置：
- 主干：`SDALR-main/model.py:28` `ResNet18_1D`
- 组网：`SDALR-main/tools.py:449` `read_model`

对应关系：
- 论文中的 `G`（特征提取器） -> `ResNet18_1D`
- 论文中的 `F`（分类头） -> `feat_classifier`
- 中间瓶颈层（可选） -> `feat_bootleneck`

说明：
- `network.py` 里也有 2D ResNet/Transformer 备选，但当前默认走 `model.py` 的 1D ResNet18。

---

## 5. 参数与论文符号对照（最常用）

- `--threshold`：伪标签可靠性阈值（论文的阈值参数，README 也强调这个参数影响大）
- `--cls_par`：可靠伪标签监督强度
- `--ent_par`：熵相关约束权重
- `--aad_par`：聚合/分离（AaD）损失权重
- `--K`：异类分离项系数（论文里固定为 0.6）
- `--mix`：CutMix 使用强度（增强可靠样本监督）

脚本默认：
- `choose_s_t_PU.sh` 里常见组合是 `threshold=0.4, K=0.6, lr=0.0005`

---

## 6. 你可以怎么快速“跑通并理解”

1. 先看源域训练日志（`weight/.../Source-源域/log&pt/.../log_xxx.txt`）：理解预训练精度。
2. 再看目标域日志（`Target-目标域/log&pt/.../log_xxx.txt`）：重点看
   - 投票前/后过滤率
   - `-1` 样本数量
   - 伪标签准确率变化
3. 再对照损失：`c_Loss/e_Loss/Aad_Loss` 三项的变化。
4. 最后看 t-SNE 图（`Picture-特征图`）验证聚合/分离是否生效。

---

## 7. 一句话结论

这套代码与论文主线是对齐的：
- 用 **多增强+投票** 做更稳的伪标签可靠性划分；
- **可靠样本** 做伪标签监督与结构对齐；
- **不可靠样本** 用熵最大化抑制负迁移；
- 再用 **聚合/分离损失（AaD）** 显式平衡可分性和多样性，最终联合优化目标模型。

---

## 8. 备注（关于论文版本）

- 你本地文件是 `2503.08749v1.pdf`。
- 我在对照时使用了同一篇 arXiv 条目 `2503.08749v1` 的 HTML 版本辅助定位方法章节与公式编号（Section 3.4, Eq.(2)-(15)）。
