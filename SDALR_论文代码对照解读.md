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

代码摘录（源域监督训练 + 保存最优模型）：

```python
# src_pretrain_RES_PU.py
mix_classifier_losss = mix_train(args, networks, inputs_source, labels_source)
...
outputs_source = networks[-1](feature_src)
classifier_losss = torch.nn.CrossEntropyLoss(reduction='none')(outputs_source, labels_source)
...
final_classifier_loss.backward()
optimizer.step()
...
if acc_s_te >= acc_init:
    for idx, net in enumerate(networks[:-1], start=1):
        torch.save(net.state_dict(), osp.join(args.output_src_logpt, f"source_{idx}.pt"))
    torch.save(networks[-1].state_dict(), osp.join(args.output_src_logpt, "source_C.pt"))
```

对应论文：
- 源域交叉熵目标（Section 3.3, Eq.(1)）

### 2.2 目标域适配（论文 3.4）

- 入口：`SDALR-main/tar_adaptation_RES_PU.py:112` 的 `train_target`
- 入口：`SDALR-main/tar_adaptation_RES_JNU.py:125`（同构）
- 批量实验脚本：`SDALR-main/choose_s_t_PU.sh`、`SDALR-main/choose_s_t_JNU.sh`

代码摘录（目标域主循环骨架）：

```python
# tar_adaptation_RES_PU.py
if iter_num % interval_iter == 0:
    mem_label, loader, fea_bank, score_bank = obtain_label(dset_loaders["train"], networks, args)
    mem_label = torch.from_numpy(mem_label).cuda()
    iter_test = iter(loader)

inputs_test, _, tar_idx = next(iter_test)
non_mask = mem_label[tar_idx] != -1
...
combined_loss = ...
entropy_loss = ...
add_loss = ...
final_loss = combined_loss + add_loss + entropy_loss
final_loss.backward()
optimizer.step()
```

---

## 3. 论文模块 与 代码模块逐项对应

## 3.1 伪标签生成与可靠性划分（论文 3.4.1, Eq.(2)-(7)）

代码位置：
- `SDALR-main/tar_adaptation_RES_PU.py:24` `obtain_label`
- `SDALR-main/tools.py:567` `obtain_bank`
- `SDALR-main/tools.py:536` `check_columns`

### 对应关系

1. **数据增强（Eq.(2)）**

代码摘录：

```python
# tar_adaptation_RES_PU.py / obtain_label
process_type = ["reverse", "mask", "shift", "none"]
for i in range(len(process_type)):
    fea_bank, label_bank, score_bank = tools.obtain_bank(loader, networks, args, process_type[i])
```

```python
# tools.py / process_inputs
if process_type == "reverse":
    inputs = torch.flip(inputs, dims=[-1])
elif process_type == "mask":
    mask_indices = np.random.choice(length, mask_size, replace=False)
    inputs[..., mask_indices] = 0
elif process_type == "shift":
    inputs = torch.roll(inputs, shifts=shift_amount, dims=-1)
```

2. **原型计算 + 距离筛选（Eq.(3)-(5)）**

代码摘录：

```python
# tar_adaptation_RES_PU.py / obtain_label
aff_bank = NP_score_bank
for _ in range(2):
    initc = aff_bank.T.dot(NP_fea_bank) / (1e-8 + aff_bank.sum(axis=0)[:, None])
    dd = cdist(NP_fea_bank, initc, args.distance)
    now_predictions = dd.argmin(axis=1)
    min_distances = dd.min(axis=1)
    close_samples_indices = np.where(min_distances > args.threshold)[0]
    aff_bank = np.eye(K)[now_predictions]
    aff_bank[close_samples_indices] = NP_score_bank[close_samples_indices]

now_predictions[close_samples_indices] = -1
prediction_bank[i] = now_predictions
```

3. **投票融合（Eq.(6)-(7)）**

代码摘录：

```python
# tar_adaptation_RES_PU.py
result = tools.check_columns(prediction_bank)
```

```python
# tools.py / check_columns
threshold = num_rows // 2
for i in range(num_cols):
    column = arr[:, i]
    counts = Counter(column)
    found = False
    for num, count in counts.items():
        if count > threshold:
            result[i] = num
            found = True
            break
    if not found:
        result[i] = -1
```

4. **类别平衡补样（additional samples）**

代码摘录：

```python
# text.py / kk
counts_dict = dict(zip(*np.unique(result, return_counts=True)))
counts_dict.pop(-1, None)
counts_dict = {key: max(counts_dict.values()) - value for key, value in counts_dict.items()}
...
process_types = ['reverse', 'shift']
...
new_data.append(tools.process_inputs(torch.stack(samples), process_type))
...
result = np.concatenate((result, np.array(new_label)))
dataset = data_list.ClearDataList_idx(datas, result)
loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.worker, drop_last=False)
```

---

## 3.2 可靠样本监督与信息最大化（论文 3.4.4）

代码位置：
- `SDALR-main/tar_adaptation_RES_PU.py` 中 `train_target`

1. **伪标签监督 CE（可靠样本）**

代码摘录：

```python
# tar_adaptation_RES_PU.py / train_target
non_mask = mem_label[tar_idx] != -1
...
if args.cls_par > 0:
    classifier_loss = loss.CrossEntropyLabelSmooth(
        num_classes=args.class_num,
        epsilon=args.smooth,
        reduction=False
    )(outputs_test[non_mask], labels_test[non_mask]) * args.cls_par
    classifier_loss *= args.cls_par
else:
    classifier_loss = torch.tensor([0.0]).cuda()
```

2. **信息最大化项（IM）**

代码摘录：

```python
# tar_adaptation_RES_PU.py / train_target
if (~non_mask).any():
    entropy_non_mask = loss.Entropy(softmax_out[~non_mask]).mean()
else:
    entropy_non_mask = 0.0

if non_mask.any():
    entropy_mask = loss.Entropy(softmax_out[non_mask]).mean()
    softmax_mean = torch.clamp(softmax_out[non_mask].mean(dim=0), min=args.epsilon)
    softmax_log_term = (-softmax_mean * torch.log(softmax_mean + args.epsilon)).sum()
else:
    entropy_mask = 0.0
    softmax_log_term = 0.0

entropy_loss = entropy_mask - entropy_non_mask - softmax_log_term
entropy_loss *= args.ent_par
```

说明：
- 代码把“可靠最小熵 + 全局类别均衡 + 不可靠熵项”合并成 `entropy_loss` 来实现。

---

## 3.3 不可靠样本熵最大化（论文 3.4.3, Eq.(10)）

代码摘录：

```python
# tar_adaptation_RES_PU.py / train_target
non_mask = mem_label[tar_idx] != -1
...
entropy_non_mask = loss.Entropy(softmax_out[~non_mask]).mean()
```

对应关系：
- 不可靠样本不进入伪标签 CE，而通过熵项参与优化，降低错误高置信伪标签风险。

---

## 3.4 特征聚合/分离约束（论文 3.4.5, Eq.(14), AaD）

代码摘录：

```python
# tar_adaptation_RES_PU.py / train_target
valid_mask = labels_test != -1
valid_features = features_test[valid_mask]
valid_labels = labels_test[valid_mask]
output_features = F.normalize(valid_features)

same_label_mask = (valid_labels.unsqueeze(0) == valid_labels.unsqueeze(1)).float()
same_label_mask.fill_diagonal_(0)
...
feature_loss = -non_zero_sums.mean() if non_zero_sums.numel() > 0 else torch.tensor(0.0, device=same_label_similarities.device)

neg_mask = 1 - same_label_mask
neg_mask.fill_diagonal_(0)
...
neg_pred_loss = non_zero_neg_sums.mean() if non_zero_neg_sums.numel() > 0 else torch.tensor(0.0, device=output_features.device)

add_loss = (feature_loss + args.K * neg_pred_loss) * args.aad_par
```

参数映射：
- 论文中背景抑制系数 `beta` -> 代码中的 `--K`（默认 0.6）
- AaD 权重 -> `--aad_par`

---

## 3.5 总目标函数（论文 3.4.6, Eq.(15)）

代码摘录：

```python
# tar_adaptation_RES_PU.py / train_target
mix_loss = mix_train(args, networks, inputs_test[non_mask], labels_test[non_mask])
...
combined_loss = torch.mean(
    torch.cat([loss for loss in [mix_loss, classifier_loss] if torch.mean(loss) > 0])
)
...
final_loss = combined_loss + add_loss + entropy_loss
final_loss.backward()
optimizer.step()
```

对应关系：
- `combined_loss`：可靠样本伪标签监督（含可选 mix）
- `add_loss`：特征聚合/分离
- `entropy_loss`：可靠/不可靠熵与全局类别多样性

---

## 4. 网络结构在论文里对应什么

代码位置：
- 主干：`SDALR-main/model.py:28` `ResNet18_1D`
- 组网：`SDALR-main/tools.py:449` `read_model`

代码摘录：

```python
# model.py
class ResNet18_1D(nn.Module):
    def __init__(self, in_channels, dropout=0.1):
        ...
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        ...
        out = self.avg_pool(out)
        out = out.view(out.size(0), -1)
        return out
```

```python
# tools.py / read_model
netF = model.ResNet18_1D(in_channels=1).cuda()
if args.layer != "None":
    netB = network.feat_bootleneck(...).cuda()
    netC = network.feat_classifier(...).cuda()
    networks = [netF, netB, netC]
else:
    netC = network.feat_classifier(...).cuda()
    networks = [netF, netC]
```

---

## 5. 参数与论文符号对照（最常用）

代码摘录（参数定义）：

```python
# tar_adaptation_RES_PU.py
parser.add_argument('--threshold', type=float, default=0.4)
parser.add_argument('--cls_par', type=float, default=1)
parser.add_argument('--ent_par', type=float, default=1)
parser.add_argument('--aad_par', type=float, default=1)
parser.add_argument('--K', type=float, default=0.6)
parser.add_argument('--mix', type=float, default=0)
```

```bash
# choose_s_t_PU.sh
parameters["lr"]="0.0005"
parameters["threshold"]="0.4"
parameters["K"]="0.6"
```

对应：
- `--threshold`：伪标签可靠性阈值
- `--cls_par`：可靠伪标签监督强度
- `--ent_par`：熵相关约束权重
- `--aad_par`：AaD 损失权重
- `--K`：异类分离项系数
- `--mix`：CutMix 强度

---

## 6. 你可以怎么快速“跑通并理解”

1. 先看源域日志（`Source-源域/log&pt/.../log_xxx.txt`），确认源模型基线。
2. 再看目标域日志（`Target-目标域/log&pt/.../log_xxx.txt`），重点看：
   - 投票前/后过滤率
   - `-1` 样本比例
   - 伪标签准确率变化
3. 对照训练打印：`c_Loss / e_Loss / Aad_Loss`。
4. 最后看 `Picture-特征图` 的 t-SNE 验证聚合/分离是否生效。

---

## 7. 一句话结论

这套代码与论文主线对齐：
- 用 **多增强 + 投票** 提升伪标签可靠性；
- 用 **可靠/不可靠分流** 降低错误伪标签带来的负迁移；
- 再用 **AaD** 提高类内紧凑与类间分离，最终联合优化目标域模型。

---

## 8. 备注（关于论文版本）

- 你本地文件是 `2503.08749v1.pdf`。
- 本文档的公式编号对应 `arXiv:2503.08749v1` 的方法章节（Section 3.4, Eq.(2)-(15)）。
