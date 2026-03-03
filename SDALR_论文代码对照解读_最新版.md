# SDALR 论文代码对照解读

## 说明
- 本文档把论文核心模块对应到源码中的关键函数，并直接贴出函数完整代码（不使用省略写法）。
- 对照基于 `2503.08749v1` 与当前仓库 `SDALR-main`。
- 阅读建议：每一节先看“论文内容速览”，再看“完整代码”，最后看“对照要点”，这样能把公式语义和实现细节一一对上。

## 论文内容速览（先读这段）
- 论文任务：在目标域无标签、且不访问源数据的场景下做故障诊断迁移（SFDA）。
- EN: Task setting is source-free domain adaptation (SFDA) for fault diagnosis, where target data are unlabeled and source data are inaccessible.
- 论文主线：先做源域监督预训练，再在目标域进行伪标签生成、可靠性划分和分流优化。
- EN: The pipeline first pretrains on the labeled source domain, then performs pseudo-label generation, reliability partitioning, and split optimization on the target domain.
- 论文关键思想：不把所有伪标签一视同仁，而是把样本分成“可靠/不可靠”两路处理，降低错误伪标签带来的负迁移。
- EN: The key idea is reliability-aware learning: reliable and unreliable pseudo-labeled samples are optimized with different objectives to reduce negative transfer.
- 与代码的总对应：`src_pretrain_RES_PU.py` 负责论文 3.3；`tar_adaptation_RES_PU.py` 负责论文 3.4；`loss.py/tools.py/text.py` 提供损失与增强、投票、补样等支撑模块。
- EN: Code mapping: Section 3.3 is implemented in `src_pretrain_RES_PU.py`; Section 3.4 in `tar_adaptation_RES_PU.py`; supporting components are in `loss.py`, `tools.py`, and `text.py`.

## A. 源域预训练（论文 3.3）
论文内容速览：
- 对应论文 Section 3.3（源域监督学习阶段）。
- EN: This part corresponds to Section 3.3, the supervised source-domain pretraining stage.
- 目标是训练出可迁移的源模型参数，后续在目标域只加载参数、不再使用源域数据。
- EN: The objective is to obtain transferable source parameters; target adaptation only loads source weights without accessing source samples.
- 核心目标函数是源域分类损失（交叉熵），代码里还叠加了 `mix_train` 的混合训练损失以增强鲁棒性。
- EN: The core objective is source-domain classification loss (cross-entropy), with additional `mix_train` augmentation loss for robustness.

对照要点：
- 参数初始化和加载：`tools.read_model(args)`。
- 优化目标：`final_classifier_loss`（由标准 CE 与 mix loss 组合）。
- 阶段产物：验证集最优权重保存为 `source_*.pt` 与 `source_C.pt`，供目标域适配阶段加载。

文件：`SDALR-main/src_pretrain_RES_PU.py`，函数：`train_source`
```python
def train_source(args, dset_loaders):
    ## 网络初始化
    networks = tools.read_model(args)

    ## 优化器设置
    param_group = []  # 创建一个空列表，用于存储网络模型中的参数组信息
    learning_rate = args.lr  # 从超参数中获取学习率
    '''
    遍历网络的所有参数
    将每个参数及其对应的学习率添加到 param_group 列表中'''
    for idx, net in enumerate(networks):
        for k, v in net.named_parameters():
            param_group += [{'params': v, 'lr': learning_rate * args.lr_f[idx]}]

    optimizer = optim.SGD(param_group)  # 使用 optim.SGD 类创建一个随机梯度下降（SGD）优化器，将参数组 param_group 传递给优化器
    optimizer = op_copy(optimizer)

    ## 参数初始化
    acc_init = 0
    iter_num = 0
    print_loss = 0
    mix_train = tools.mix_train()
    max_iter = args.max_epoch * len(dset_loaders["train"])
    interval_iter = max_iter // args.interval
    over_time = time.time()

    for net in networks:
        net.train()

    ## 迭代训练过程
    for epoch in range(args.max_epoch):
        iter_source = iter(dset_loaders["train"])
        for inputs_source, labels_source, _ in iter_source:

            '''
            检查当前批次的样本数量是否为 1，如果是则跳过这个批次。
            这可能是为了避免在批次大小为 1 时出现问题，因为某些操作（如 Batch Normalization）可能需要更多的样本。'''
            if inputs_source.size(0) == 1:
                continue

            # 更新迭代次数，用于学习率调度
            iter_num += 1
            # 学习率更新
            lr_scheduler(optimizer, iter_num=iter_num, max_iter=max_iter)

            inputs_source, labels_source = inputs_source.cuda(), labels_source.cuda()

            mix_classifier_losss = mix_train(args, networks, inputs_source, labels_source)

            feature_src = inputs_source
            for net in networks[:-1]:
                feature_src = net(feature_src)

            # 分类器 用于对处理后的特征进行分类，得到源域的分类结果
            outputs_source = networks[-1](feature_src)
            # 使用交叉熵损失计算分类器的损失。这里采用了标签平滑技术
            # classifier_losss = CrossEntropyLabelSmooth(
            #     num_classes=args.class_num, epsilon=args.smooth, reduction=False)(
            #     outputs_source, labels_source)

            classifier_losss = torch.nn.CrossEntropyLoss(reduction='none')(outputs_source, labels_source)

            if torch.mean(mix_classifier_losss) == 0:
                final_classifier_loss = torch.mean(classifier_losss)
            elif torch.mean(classifier_losss) == 0:
                final_classifier_loss = torch.mean(mix_classifier_losss)
            else:
                final_classifier_loss = torch.mean(torch.cat((mix_classifier_losss, classifier_losss), dim=0))

            print_loss = final_classifier_loss
            optimizer.zero_grad()
            final_classifier_loss.backward()
            optimizer.step()

        # 每轮次之后计算loss
        print("轮次:{:·>3d}/{:·>3d} || loss:{:4.3f} || 耗时：{:4.2f}s".format(epoch + 1,
                                                                             args.max_epoch,
                                                                             print_loss,
                                                                             time.time() - over_time))

        ## 性能评估
        if iter_num % interval_iter == 0 or iter_num == max_iter:
            for net in networks:
                net.eval()

            # 开始计算正确率
            acc_s_te, acc_matrix, _ = tools.cal_acc(dset_loaders['val'], networks)
            log_str = '任务: {}; mix批次:{:·>5d}; 批次:{:·>5d}/{:·>5d}; 总正确率 = {:4.2f}%'. \
                          format(args.name_src, mix_train.mix_iter_num, iter_num, max_iter, acc_s_te) + '\n'
            correct_rate, acc_str = tools.print_acc(acc_matrix)
            log_str += acc_str

            args.out_file.write(log_str + '\n')
            args.out_file.flush()
            print(log_str + '\n')

            if acc_s_te >= acc_init:
                ## 更新正确率
                acc_init = acc_s_te

                ## 保存模型
                for idx, net in enumerate(networks[:-1], start=1):
                    best_net = net.state_dict()
                    torch.save(best_net, osp.join(args.output_src_logpt, f"source_{idx}.pt"))

                best_netC = networks[-1].state_dict()
                torch.save(best_netC, osp.join(args.output_src_logpt, "source_C.pt"))

            for net in networks:
                net.train()

        over_time = time.time()

        ## 测试自家测试集
        if iter_num == max_iter:
            for idx, net in enumerate(networks[:-1], start=1):
                net.load_state_dict(torch.load(f"{args.output_src_logpt}/source_{idx}.pt"))
            networks[-1].load_state_dict(torch.load(f"{args.output_src_logpt}/source_C.pt"))

            for net in networks:
                net.eval()

            acc_s_te, acc_matrix, _ = tools.cal_acc(dset_loaders['test'], networks)
            log_str = '测试集任务: {}; 总正确率 = {:4.2f}%'.format(args.name_src, acc_s_te) + '\n'
            correct_rate, acc_str = tools.print_acc(acc_matrix)
            log_str += acc_str

            args.out_file.write(log_str + '\n')
            args.out_file.flush()
            print(log_str + '\n')

            # 将测试集成绩记录在案
            args.class_acc_list = [np.mean(correct_rate)] + correct_rate
            args.acc_list[args.s] = acc_s_te

            for net in networks:
                net.train()

    return networks
```

## B. 伪标签生成与可靠性划分（论文 3.4.1, Eq.(2)-(7)）
论文内容速览：
- 对应论文 Section 3.4.1，核心是“多视角预测 + 原型细化 + 一致性投票”来构建更可靠伪标签。
- EN: This matches Section 3.4.1, where reliable pseudo labels are built via multi-view prediction, prototype refinement, and consistency voting.
- 论文里先对同一样本做多种变换得到多视角预测，再通过原型距离迭代修正，最后按一致性规则决定最终伪标签。
- EN: Each sample is transformed into multiple views, refined iteratively with prototype distances, and finalized by consistency-based voting.
- 无法稳定归类的样本会被标记为“不可靠”（代码中为 `-1`）；在训练中它们不参与伪标签 CE，并通过熵项抑制过度自信。
- EN: Samples that cannot be stably assigned are marked unreliable (`-1`); they are excluded from pseudo-label CE and regularized by entropy terms to suppress overconfidence.

对照要点：
- 多视角增强：`process_type = ["reverse", "mask", "shift", "none"]`。
- 原型与距离更新：`initc -> cdist -> now_predictions` 的两轮迭代。
- 不可靠样本标记：`now_predictions[close_samples_indices] = -1`。
- 多视角投票融合：`tools.check_columns(prediction_bank)` 输出最终伪标签。

文件：`SDALR-main/tar_adaptation_RES_PU.py`，函数：`obtain_label`
```python
def obtain_label(loader, networks, args):
    process_type = ["reverse", "mask", "shift", "none"]  #
    prediction_bank = np.zeros((len(process_type), len(loader.dataset)))
    for i in range(len(process_type)):
        print(f"样本变换：{process_type[i]}")
        fea_bank, label_bank, score_bank = tools.obtain_bank(loader, networks, args, process_type[i])
        '''
        fea_bank 包含所有测试样本的特征
        score_bank 包含所有测试样本的分类输出
        label_bank 包含所有测试样本的真实标签。'''
        # 据 softmax 输出，找到每个样本最可能的类别
        _, old_predictions = torch.max(score_bank, 1)
        old_predictions = old_predictions.cpu().numpy()

        # 对特征矩阵进行 L2 范数归一化，以便进行余弦相似度计算
        # 增加一个常数偏置维度可以避免某些情况下特征向量的范数为零，从而避免数值不稳定性问题。
        if args.distance == 'cosine':
            pass
            NP_fea_bank = torch.cat((fea_bank, torch.ones(fea_bank.size(0), 1)), 1)
            NP_fea_bank = (NP_fea_bank.t() / torch.norm(NP_fea_bank, p=2, dim=1)).t()

        # 计算分类的类别数
        K = score_bank.size(1)

        ## 整体转换回NumPy
        # 将特征矩阵移回 CPU 并转换为 NumPy 数组
        NP_fea_bank = NP_fea_bank.float().cpu().numpy()
        # 将特征矩阵移回 CPU 并转换为 NumPy 数组
        NP_score_bank = score_bank.float().cpu().numpy()
        # 将特征矩阵移回 CPU 并转换为 NumPy 数组
        NP_label_bank = label_bank.numpy()

        aff_bank = NP_score_bank
        '''迭代循环，进行了原型生成和伪标签更新的过程，这是基于原型和距离计算的类别估计'''
        for _ in range(2):
            # 计算原型的初始化位置，通过将分类概率与特征矩阵相乘
            initc = aff_bank.T.dot(NP_fea_bank) / (1e-8 + aff_bank.sum(axis=0)[:, None])
            # 计算所有样本与初始化原型之间的距离，使用指定的距离度量方式（余弦相似度）
            dd = cdist(NP_fea_bank, initc, args.distance)

            # 根据每个样本调整后的距离的最小值来更新伪标签
            now_predictions = dd.argmin(axis=1)
            min_distances = dd.min(axis=1)

            # 找到高于阈值的样本索引，越大越不相似
            close_samples_indices = np.where(min_distances > args.threshold)[0]
            # 将伪标签转换为一个one-hot形式的矩阵，用于下一轮迭代
            aff_bank = np.eye(K)[now_predictions]
            aff_bank[close_samples_indices] = NP_score_bank[close_samples_indices]

        # 将选择困难症样本以-1的方式保存到predict中
        now_predictions[close_samples_indices] = -1
        prediction_bank[i] = now_predictions

    result = tools.check_columns(prediction_bank)
    _, counts = np.unique(result, return_counts=True)
    add_loader, add_result, add_fea_bank, add_score_bank, add_log = text.kk(args, loader, result, networks, fea_bank,
                                                                            score_bank)

    # 计算正确率（未过滤）
    pseudo_acc_all = np.mean(result == NP_label_bank)
    nonpseudo_acc_all = np.mean(old_predictions == NP_label_bank)
    # 计算正确率（默认过滤）
    pseudo_acc = np.mean(result[result != -1] == NP_label_bank[result != -1])
    nonpseudo_acc = np.mean((old_predictions[result != -1] == NP_label_bank[result != -1]))
    _, now_matrix = tools.cal_acc_matrix(NP_label_bank[result != -1], result[result != -1])
    _, now_print_matrix = tools.print_acc(now_matrix)

    # 过滤掉的标签的正确率
    filter_nonpseudo_acc = np.mean((old_predictions[result == -1] == NP_label_bank[result == -1]))
    _, filter_matrix = tools.cal_acc_matrix(NP_label_bank[result == -1], old_predictions[result == -1])
    _, now_filter_matrix = tools.print_acc(filter_matrix)

    # 保存在日志中
    log_str = f'未过滤\t未用伪标签：{nonpseudo_acc_all * 100:.2f}% -> 使用伪标签：{pseudo_acc_all * 100:.2f}%\n' \
              f'已过滤\t未用伪标签：{nonpseudo_acc * 100:.2f}% -> 使用伪标签：{pseudo_acc * 100:.2f}%\n' \
              f'排除样本：{counts[0]}|{len(fea_bank)}\t剩余：' + ', '.join(map(str, counts[1:])) + "\n"
    log_str += add_log
    log_str += now_print_matrix
    log_str += f'\n被排除样本 正确率：{filter_nonpseudo_acc * 100:.2f}%\n'
    log_str += now_filter_matrix
    args.out_file.write(log_str + '\n')
    args.out_file.flush()
    print(log_str + '\n')

    return add_result.astype('int'), add_loader, add_fea_bank, add_score_bank
```

文件：`SDALR-main/tools.py`，函数：`process_inputs`
```python
def process_inputs(inputs, process_type):
    if process_type == "reverse":
        # 翻转数据
        inputs = torch.flip(inputs, dims=[-1])
    elif process_type == "mask":
        # 随机遮盖1/10的样本
        length = inputs.shape[-1]
        mask_size = length // 10  # 需要遮盖的总元素数
        # 随机选择需要遮盖的索引
        mask_indices = np.random.choice(length, mask_size, replace=False)  # 随机选出不重复的索引
        # 将这些索引位置的元素置为0
        inputs[..., mask_indices] = 0
    elif process_type == "shift":
        # 随机位移样本前后1/5
        length = inputs.shape[-1]
        shift_size = length // 5
        shift_amount = -shift_size if np.random.choice([True, False]) else shift_size
        inputs = torch.roll(inputs, shifts=shift_amount, dims=-1)
    # 如果为 none 或者其他值则不处理
    return inputs
```

文件：`SDALR-main/tools.py`，函数：`check_columns`
```python
def check_columns(arr):
    # 获取二维数组的行数和列数
    num_rows = arr.shape[0]
    num_cols = arr.shape[1]

    # 如果行数为1，直接返回该行作为结果
    if num_rows == 1:
        return arr.flatten()

    # 计算行数的一半向上取整
    threshold = num_rows // 2
    # 初始化一个长度为列数的一维数组
    result = np.empty(num_cols, dtype=int)
    # 遍历每一列
    for i in range(num_cols):
        # 统计每列中元素的出现次数
        column = arr[:, i]
        counts = Counter(column)
        # 检查是否有数字出现次数超过行数的一半
        found = False
        for num, count in counts.items():
            if count > threshold:
                result[i] = num
                found = True
                break
        # 如果没有数字的出现次数超过行数的一半，则设置为-1
        if not found:
            result[i] = -1
    return result
```

文件：`SDALR-main/tools.py`，函数：`obtain_bank`
```python
def obtain_bank(loader, networks, args, process_type="none"):
    num_sample = len(loader.dataset)

    fea_bank = torch.randn(num_sample, args.bottleneck if args.layer != "None" else args.window)
    label_bank = torch.randn(num_sample, dtype=torch.float32)
    score_bank = torch.randn(num_sample, args.class_num).cuda()

    # 该部分不需要反向传播
    with torch.no_grad():
        for data in iter(loader):
            inputs = data[0]
            labels = data[1]
            indx = data[-1]
            inputs = inputs.cuda()

            # 对inputs进行处理
            inputs = process_inputs(inputs, process_type)  # 根据参数进行处理

            # 将输入数据传递到 netF 进行特征提取，然后通过 netB 得到特征
            features = inputs
            for net in networks[:-1]:
                features = net(features)

            # 对特征进行归一化
            output_norm = F.normalize(features)
            # 使用 Softmax 得到分类概率
            outputs = nn.Softmax(-1)(networks[-1](features))

            # 将这些特征存储在 fea_bank 中
            fea_bank[indx] = output_norm.detach().clone().cpu()
            # 将真标签存放在 label_bank 中
            label_bank[indx] = labels.float()
            # 将分类概率存储在 score_bank 中
            score_bank[indx] = outputs.detach().clone()  # .cpu()

    # print("仓库数据更新完成")

    return fea_bank, label_bank, score_bank
```

文件：`SDALR-main/text.py`，函数：`kk`（类别平衡补样）
```python
def kk(args, loader, result, networks, fea_bank, score_bank):
    SEED = args.seed
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.backends.cudnn.deterministic = True
    # 创建一个足够大的空张量来存储所有数据
    datas = torch.empty((len(loader.dataset),) + loader.dataset[0][0].shape, dtype=torch.float32)
    # 遍历 DataLoader
    for data, _, idx in iter(loader):
        datas[idx] = data

    datas = torch.stack([data[0] for data in loader.dataset])
    counts_dict = dict(zip(*np.unique(result, return_counts=True)))
    counts_dict.pop(-1, None)
    counts_dict = {key: max(counts_dict.values()) - value for key, value in counts_dict.items()}

    # 初始化一个空字典
    grouped_data = {}

    # 遍历 result 和 datas，将数据按标签分组
    for data, label in zip(datas, result):
        if label not in grouped_data:
            grouped_data[label] = []  # 创建新的列表
        grouped_data[label].append(data)  # 将数据添加到对应的列表中
    grouped_data.pop(-1, None)

    # 假设处理类型列表
    process_types = ['reverse', 'shift']  # 可以根据需要添加更多处理类型

    # 新字典存放处理后的样本
    processed_data = {}
    processed_label = {}

    # 遍历每个标签
    for label, count in counts_dict.items():
        if label in grouped_data:  # 确保标签在 grouped_data 中存在
            # 随机选择 count 个样本
            selected_samples = random.sample(grouped_data[label], min(count, len(grouped_data[label])))

            # 为每个样本随机选择处理类型
            for sample in selected_samples:
                process_type = random.choice(process_types)
                if process_type not in processed_data:
                    processed_data[process_type] = []  # 创建新的列表
                    processed_label[process_type] = []
                processed_data[process_type].append(sample)
                processed_label[process_type].append(label)


    # 逐批次处理样本
    new_data = []
    new_label = []
    for process_type, samples in processed_data.items():
        # 调用 process_inputs 函数处理当前处理类型的所有样本
        new_data.append(tools.process_inputs(torch.stack(samples), process_type))
        new_label.extend(processed_label[process_type])

    if new_data:  # 如果 new_data 不为空
        new_data = torch.cat(new_data, dim=0)

        # 遍历数据，按批次输入模型
        with torch.no_grad():
            for i in range(0, new_data.shape[0], 32):
                # 获取当前批次的样本
                inputs = new_data[i:i + 32].cuda()  # 取到最后不够 a 个时也要取

                # 输入模型
                # 将输入数据传递到 netF 进行特征提取，然后通过 netB 得到特征
                features = inputs
                for net in networks[:-1]:
                    features = net(features)

                # 对特征进行归一化
                output_norm = F.normalize(features)
                # 使用 Softmax 得到分类概率
                outputs = nn.Softmax(-1)(networks[-1](features))

                try:
                    new_fea_bank = torch.cat([new_fea_bank, output_norm.detach().clone().cpu()], dim=0)
                    new_score_bank = torch.cat([new_score_bank, outputs.detach().clone()])
                except NameError:
                    new_fea_bank = output_norm.detach().clone().cpu()
                    new_score_bank = outputs.detach().clone()

        _, predictions = torch.max(new_score_bank, 1)
        acc = torch.mean((predictions == torch.tensor(new_label).cuda()).float())
        log = f'增添样本：{sum(counts_dict.values())}\t\t细则：' + ', '.join(
            [str(value) for key, value in sorted(counts_dict.items())]) + f'\t正确率估算：{acc * 100:.2f}%' + "\n"
        fea_bank = torch.cat([fea_bank, new_fea_bank], dim=0)
        score_bank = torch.cat([score_bank, new_score_bank])
        result = np.concatenate((result, np.array(new_label)))
        datas = torch.cat([datas, new_data], dim=0)

    else:
        log = f'增添样本：{sum(counts_dict.values())}\t\t细则：' + ', '.join(
            [str(value) for key, value in sorted(counts_dict.items())])

    dataset = data_list.ClearDataList_idx(datas, result)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.worker, drop_last=False
    )

    return loader, result, fea_bank, score_bank, log
    pass
```

## C. 目标域训练主循环（论文 3.4.2-3.4.6）
论文内容速览：
- 对应论文 3.4 的联合优化阶段：伪标签监督、信息最大化、可靠/不可靠分流、聚合分离约束统一在一个训练循环内。
- EN: This is the joint optimization stage in Section 3.4, combining pseudo-label supervision, information maximization, reliability splitting, and aggregation-dispersion constraints.
- 训练并不是每个 batch 都重新打伪标签，而是按间隔更新 `mem_label`，降低开销并保持阶段稳定。
- EN: Pseudo labels are refreshed periodically (not every batch) through `mem_label`, balancing computational cost and training stability.
- 论文强调“可靠样本强化判别，不可靠样本抑制过度自信”，代码通过 `non_mask` 分支实现。
- EN: The paper stresses discriminative learning on reliable samples and confidence suppression on unreliable samples, implemented by the `non_mask` branch.

对照要点：
- 伪标签刷新：`if iter_num % interval_iter == 0: mem_label = obtain_label(...)`。
- 可靠样本筛选：`non_mask = mem_label[tar_idx] != -1`。
- 总损失组合：`final_loss = combined_loss + add_loss + entropy_loss`。
- 评估与最佳模型：按验证集准确率保存到目标目录 `output_tar_logpt`，文件名实际为 `source_*.pt/source_C.pt`。

文件：`SDALR-main/tar_adaptation_RES_PU.py`，函数：`train_target`
```python
def train_target(args, dset_loaders, networks):
    ## 网络初始化
    global fea_bank, label_bank, score_bank

    ## 参数设置
    ## 优化器设置
    param_group = []  # 创建一个空列表，用于存储网络模型中的参数组信息
    learning_rate = args.lr  # 从超参数中获取学习率
    '''
    遍历网络的所有参数
    将每个参数及其对应的学习率添加到 param_group 列表中'''
    for idx, net in enumerate(networks):
        for k, v in net.named_parameters():
            param_group += [{'params': v, 'lr': learning_rate * args.lr_f[idx]}]

    optimizer = optim.SGD(param_group)
    optimizer = op_copy(optimizer)

    for net in networks:
        net.eval()

    ## 开始训练
    # 训练参数初始化
    initial_threshold = args.threshold  # 初始化args.threshold
    max_iter = args.max_epoch * len(dset_loaders["train"])  # 最大训练批次
    interval_iter = max_iter // args.interval  # 诊断间隔
    iter_num = 0  # 当前批次数
    acc_init = 0  # 正确率记录
    start = time.time()  # 开始时间设置
    real_max_iter = max_iter
    mix_train = tools.mix_train()

    # 跑前看看正确率
    acc_t_te, acc_matrix, _ = tools.cal_acc(dset_loaders["val"], networks)
    log_str = "任务: {}; 批次:{:·>5d}/{:·>5d};  总正确率: {:4.2f}%". \
                  format(args.name, iter_num, max_iter, acc_t_te) + "\n"
    correct_rate, acc_str = tools.print_acc(acc_matrix)
    log_str += acc_str

    args.out_file.write(log_str + "\n")
    args.out_file.flush()

    print(log_str + "\n")

    for net in networks:
        net.train()

    # 迭代训练
    while iter_num < real_max_iter:
        # 检查是否到了伪标签生成(更新)的时间点
        #### 实验：检查是否到了更新仓库数据的时间点
        # 通过伪标签权重 args.cls_par 判断是否使用伪标签，如果 cls_par > 0，则使用伪标签
        if iter_num % interval_iter == 0:
            for net in networks:
                net.eval()
            mem_label, loader, fea_bank, score_bank = obtain_label(dset_loaders["train"], networks, args)
            # 将生成的伪标签从NumPy数组转换为PyTorch张量，并将其移动到GPU上
            mem_label = torch.from_numpy(mem_label).cuda()
            # 将生成伪标签的数据与“标签”再次丢入DataLoader中，借助伪标签进行后续训练
            for net in networks:
                net.train()
            # 由于数据集发生变动，因此直接重新设置迭代器
            iter_test = iter(loader)

        try:
            # 从目标域数据集中获取一个 batch 的数据
            inputs_test, _, tar_idx = next(iter_test)
        except:
            # 如果迭代器耗尽，则重新获取新的迭代器
            iter_test = iter(loader)
            inputs_test, _, tar_idx = next(iter_test)

        # -1是选择困难症样本，在伪标签损失中应该剔除掉
        # 制作掩码列表，防止选择困难样本进入伪标签损失
        non_mask = mem_label[tar_idx] != -1

        # 忽略包含单个样本的 batch 或 全-1样本
        if inputs_test.size(0) == 1 or not torch.any(non_mask):
            if not torch.any(non_mask):
                iter_num += 1
            continue

        # 将输入数据移至 GPU
        inputs_test = inputs_test.cuda()
        # 更新迭代次数
        iter_num += 1

        # 调整优化器的学习率
        lr_scheduler(optimizer, iter_num=iter_num, max_iter=max_iter)

        # 预测值
        labels_test = mem_label[tar_idx]
        # 梯度清零
        optimizer.zero_grad()

        '''____________________________________mix伪标签损失____________________________________'''
        mix_loss = mix_train(args, networks, inputs_test[non_mask], labels_test[non_mask])

        '''____________________________________经过模型____________________________________'''
        features_test = inputs_test
        for net in networks[:-1]:
            features_test = net(features_test)
        # 分类器 用于对处理后的特征进行分类，得到源域的分类结果
        outputs_test = networks[-1](features_test)
        softmax_out = nn.Softmax(dim=1)(outputs_test)

        '''____________________________________伪标签损失计算____________________________________'''
        # args.cls_par 表示使用伪标签的权重，如果大于零则使用伪标签
        if args.cls_par > 0:
            # 使用交叉熵损失计算分类器损失
            classifier_loss = loss.CrossEntropyLabelSmooth(
                num_classes=args.class_num,
                epsilon=args.smooth,
                reduction=False
            )(outputs_test[non_mask], labels_test[non_mask]) * args.cls_par
            # 将分类器损失乘以权重 args.cls_par
            classifier_loss *= args.cls_par

        else:  # 如果不使用伪标签，则将分类器损失设置为零
            classifier_loss = torch.tensor([0.0]).cuda()

        '''____________________________________伪标签(包含Mix和原始)损失____________________________________'''
        combined_loss = torch.mean(
            torch.cat([loss for loss in [mix_loss, classifier_loss] if torch.mean(loss) > 0])
        )

        '''____________________________________熵损失____________________________________'''
        # 检查非掩码样本是否存在
        if (~non_mask).any():
            entropy_non_mask = loss.Entropy(softmax_out[~non_mask]).mean()
        else:
            entropy_non_mask = 0.0  # 如果无有效非掩码样本，设置为 0

        if non_mask.any():
            entropy_mask = loss.Entropy(softmax_out[non_mask]).mean()
            softmax_mean = torch.clamp(softmax_out[non_mask].mean(dim=0), min=args.epsilon)
            softmax_log_term = (-softmax_mean * torch.log(softmax_mean + args.epsilon)).sum()
        else:
            entropy_mask = 0.0
            softmax_log_term = 0.0

        # 计算最终损失
        entropy_loss = entropy_mask - entropy_non_mask - softmax_log_term
        entropy_loss *= args.ent_par

        '''____________________________________add损失______________________________________'''
        # 排除标签为 -1 的样本
        valid_mask = labels_test != -1  # 筛选有效样本
        valid_features = features_test[valid_mask]  # 有效样本的特征
        valid_labels = labels_test[valid_mask]  # 有效样本的标签
        valid_softmax = softmax_out[valid_mask]

        # 正则化有效样本的特征
        output_features = F.normalize(valid_features)

        # # 正则化有效样本的特征
        # output_features = valid_softmax

        # ---------------------------1. 同标签样本损失（正样本损失）-------------------------
        # 构建同标签样本的掩码
        same_label_mask = (valid_labels.unsqueeze(0) == valid_labels.unsqueeze(1)).float()  # valid_batch x valid_batch
        same_label_mask.fill_diagonal_(0)  # 去掉对角线上的自身样本

        # 筛选同标签的样本对特征
        same_label_features = output_features.unsqueeze(0) * same_label_mask.unsqueeze(
            -1)  # valid_batch x valid_batch x feature_dim
        same_label_similarities = (same_label_features @ output_features.unsqueeze(-1)).squeeze(
            -1)  # valid_batch x valid_batch

        # 每行求和以计算同标签的相似度
        row_sums = same_label_similarities.sum(dim=1)

        # 保留非零元素，并计算正样本损失（feature_loss）
        non_zero_sums = row_sums[row_sums != 0]
        feature_loss = -non_zero_sums.mean() if non_zero_sums.numel() > 0 else torch.tensor(0.0, device=same_label_similarities.device)

        # ---------------------------2. 不同标签样本损失（负样本损失）---------------------------
        # 构建不同标签的掩码
        neg_mask = 1 - same_label_mask
        neg_mask.fill_diagonal_(0)  # 自身样本不作为负样本

        # 筛选不同标签的样本对特征
        neg_label_features = output_features.unsqueeze(0) * neg_mask.unsqueeze(
            -1)  # valid_batch x valid_batch x feature_dim
        neg_label_similarities = (neg_label_features @ output_features.unsqueeze(-1)).squeeze(
            -1)  # valid_batch x valid_batch

        # 筛选不同标签样本的相似度并按行求和
        row_sums_neg = neg_label_similarities.sum(dim=1)  # 每行求和

        # 保留非零元素并计算负样本损失
        non_zero_neg_sums = row_sums_neg[row_sums_neg != 0]
        neg_pred_loss = non_zero_neg_sums.mean() if non_zero_neg_sums.numel() > 0 else torch.tensor(0.0,
                                                                                                    device=output_features.device)

        # **最终 add 损失**
        add_loss = (feature_loss + args.K * neg_pred_loss) * args.aad_par

        # 打印情况
        if ((iter_num) % len(dset_loaders["train"])) == 0:
            print(
                "轮次:{:·>3d}/{:·>3d} || c_Loss:{:4.3f} || e_Loss:{:4.3f} || Aad_Loss:{:4.3f} || 耗时：{:4.2f}s".format(
                    iter_num // len(dset_loaders["train"]),
                    args.max_epoch,
                    combined_loss,
                    entropy_loss,
                    add_loss,
                    time.time() - start))
            start = time.time()

        final_loss = combined_loss + add_loss + entropy_loss

        # 反向传播
        final_loss.backward()
        optimizer.step()

        ## 正确率计算并且保存最佳模型
        if iter_num % interval_iter == 0 or iter_num == max_iter:
            for net in networks:
                net.eval()

            acc_t_te, acc_matrix, _ = tools.cal_acc(dset_loaders["val"], networks)
            log_str = "任务: {}; mix批次:{:·>5d}; 批次:{:·>5d}/{:·>5d};  总正确率: {:4.2f}%". \
                          format(args.name, mix_train.mix_iter_num, iter_num, max_iter, acc_t_te) + "\n"

            correct_rate, acc_str = tools.print_acc(acc_matrix)
            log_str += acc_str

            args.out_file.write(log_str + "\n")
            args.out_file.flush()
            print(log_str + "\n")

            for net in networks:
                net.train()

            if acc_t_te > acc_init:
                ## 更新正确率
                acc_init = acc_t_te

                ## 保存模型
                for idx, net in enumerate(networks[:-1], start=1):
                    best_net = net.state_dict()
                    torch.save(best_net, osp.join(args.output_tar_logpt, f"source_{idx}.pt"))
                best_netC = networks[-1].state_dict()
                torch.save(best_netC, osp.join(args.output_tar_logpt, "source_C.pt"))

        if iter_num == max_iter:
            for idx, net in enumerate(networks[:-1], start=1):
                net.load_state_dict(torch.load(f"{args.output_tar_logpt}/source_{idx}.pt"))
            networks[-1].load_state_dict(torch.load(f"{args.output_tar_logpt}/source_C.pt"))

            for net in networks:
                net.eval()

            acc_t_te, acc_matrix, _ = tools.cal_acc(dset_loaders["test"], networks)
            log_str = '测试集任务: {}; 总正确率 = {:4.2f}%'.format(args.name, acc_t_te) + '\n'
            correct_rate, acc_str = tools.print_acc(acc_matrix)
            log_str += acc_str

            args.out_file.write(log_str + '\n')
            args.out_file.flush()
            print(log_str + '\n')

            # 将测试集成绩记录在案
            args.class_acc_list = [np.mean(correct_rate)] + correct_rate
            args.acc_list[args.find_k(args.s, args.t)] = acc_t_te

            for net in networks:
                net.train()

    return networks
```

## D. 损失函数与混合训练
论文内容速览：
- 本节对应论文联合目标中的具体损失部件实现。
- EN: This section implements the concrete loss components of the paper's joint objective.
- `Entropy` 提供熵项计算，用于可靠/不可靠样本分流下的信息论约束。
- EN: `Entropy` computes the entropy-based regularization term used under the reliable/unreliable split.
- `mix_train` 通过时域混合与标签混合构造更难样本，提升分类边界的鲁棒性。
- EN: `mix_train` builds harder examples via temporal and label mixing, improving decision-boundary robustness.

对照要点：
- 熵函数实现：`loss.py::Entropy`。
- 标签平滑 CE：`loss.py::CrossEntropyLabelSmooth`。
- 混合训练入口：`tools.py::mix_train`，在源域训练和目标域训练里都被调用。

文件：`SDALR-main/loss.py`，函数：`Entropy`
```python
def Entropy(input_):
    epsilon = 1e-5
    entropy = -input_ * torch.log(input_ + epsilon)
    entropy = torch.sum(entropy, dim=1)
    return entropy
```

文件：`SDALR-main/loss.py`，类：`CrossEntropyLabelSmooth`
```python
class CrossEntropyLabelSmooth(nn.Module):
    """Cross entropy loss with label smoothing regularizer.
    Reference:
    Szegedy et al. Rethinking the Inception Architecture for Computer Vision. CVPR 2016.
    Equation: y = (1 - epsilon) * y + epsilon / K.
    Args:
        num_classes (int): number of classes.
        epsilon (float): weight.
    """
    def __init__(self, num_classes, epsilon=0.1, use_gpu=True, reduction=True):
        super(CrossEntropyLabelSmooth, self).__init__()
        self.num_classes = num_classes  # 类别的数量
        self.epsilon = epsilon  # 平滑参数，用于调节标签平滑的强度
        self.use_gpu = use_gpu  # 是否使用GPU加速
        self.reduction = reduction  # 是否对损失进行降维（求均值），默认为True
        self.logsoftmax = nn.LogSoftmax(dim=1)  # 创建一个 LogSoftmax 操作，用于计算对数概率

    def forward(self, inputs, targets):
        """
        Args:
            inputs: 模型的原始预测矩阵（softmax之前）的形状为 (batch_size, num_classes)
            targets: 真实标签的张量，形状为 (batch_size)
        """
        log_probs = self.logsoftmax(inputs)  # 计算模型预测的对数概率(先softmax再log)
        # 将真实标签转换为one-hot形式，用于与预测概率计算损失(即：“0, 0, 0, 1, 0, 0, 0.....”形式)
        #targets = torch.zeros(log_probs.size()).scatter_(1, targets.unsqueeze(1).cpu(), 1)
        targets = torch.zeros(log_probs.size()).scatter_(1, targets.unsqueeze(1).cpu().long(), 1)
        if self.use_gpu:  # 如果使用 GPU，则将 targets 移至 GPU
            targets = targets.cuda()

        # 对one-hot标签进行平滑处理，即在原始标签上加入一些噪声，以提高模型的泛化性
        targets = (1 - self.epsilon) * targets + self.epsilon / self.num_classes
        # 计算交叉熵损失
        loss = (-targets * log_probs).sum(dim=1)
        if self.reduction:  # 如果 reduction 为 True，则返回损失的均值
            return loss.mean()
        else:  # 否则，返回未降维的损失
            return loss
```

文件：`SDALR-main/tools.py`，类：`mix_train`
```python
class mix_train():
    def __init__(self):
        self.mix_iter_num = 0

    def __call__(self, args, networks, inputs, labels):
        mix_classifier_losss = []

        # 分类损失计算
        args_cls_par = getattr(args, 'cls_par', 1)

        if args_cls_par > 0:
            for i in range(int(args.mix) + 1):
                if np.random.rand(1) < args.mix - i:  # 进行 CutMix 的概率为 args.mix
                    self.mix_iter_num += 1
                    inputs_mix, pred_a, pred_b, lam = mix.cutmix_1d(inputs, labels)

                    # 前向传播
                    outputs_mix = inputs_mix
                    for network in networks:
                        outputs_mix = network(outputs_mix)

                    criterion = loss.CrossEntropyLabelSmooth(
                        num_classes=args.class_num, epsilon=args.smooth, reduction=False)
                    loss_value = mix.cutmix_criterion(criterion, outputs_mix, pred_a, pred_b, lam)
                    mix_classifier_losss.append(loss_value * args_cls_par)

        if mix_classifier_losss:
            mix_classifier_losss = torch.stack(mix_classifier_losss).view(-1)
        else:
            mix_classifier_losss = torch.tensor([0.0]).cuda()

        return mix_classifier_losss
```

## E. 模型装配与主干网络
论文内容速览：
- 本节是论文方法落地的“网络工程层”：把特征提取器、瓶颈层、分类头拼接成可训练链路。
- EN: This section is the engineering layer of the method, composing feature extractor, bottleneck, and classifier into a trainable pipeline.
- 代码支持不同 backbone（1D-ResNet 变体等），并统一成 `networks=[netF, netB, netC]` 结构。
- EN: The implementation supports different backbones (e.g., 1D-ResNet variants) and unifies them as `networks=[netF, netB, netC]`.
- 该结构直接对应论文中的“特征编码 + 分类决策”两阶段表征。
- EN: This structure directly corresponds to the paper's two-stage representation: feature encoding plus classification decision.

对照要点：
- 模型装配入口：`tools.read_model(args, model_path=None)`。
- 主干网络定义：`network.py` 中 `ResBase`、`oneD_Meta_ACON`、`Bottleneck`、`feat_classifier`。
- 迁移阶段权重加载：`read_model(..., model_path=...)` 读取源模型保存参数。

文件：`SDALR-main/tools.py`，函数：`read_model`
```python
def read_model(args, model_path=None):

    # # set base network
    # netF = network.ResBase(res_name=args.net).cuda()
    netF = model.ResNet18_1D(in_channels=1).cuda()
    # netF = network.TransformerEncoder(input_dim=args.input_dim, window=args.window, stride=args.stride,
    #                                   dropout=args.dropout, n_head=args.n_head, n_layers=args.n_layer,
    #                                   p_choose=args.PEmbedding, embed=args.PTEmbedding).cuda()

    if args.layer != "None":
        netB = network.feat_bootleneck(type=args.layer, feature_dim=netF.in_features,
                                       bottleneck_dim=args.bottleneck).cuda()
        netC = network.feat_classifier(type=args.classifier, class_num=args.class_num,
                                       bottleneck_dim=args.bottleneck).cuda()
        networks = [netF, netB, netC]
    else:
        netC = network.feat_classifier(type=args.classifier, class_num=args.class_num,
                                       bottleneck_dim=netF.in_features).cuda()
        networks = [netF, netC]

    if model_path is not None:
        for idx, net in enumerate(networks[:-1], start=1):
            net.load_state_dict(torch.load(f"{model_path}/source_{idx}.pt"))
        networks[-1].load_state_dict(torch.load(f"{model_path}/source_C.pt"))

    for net in networks:
        net.eval()

    return networks
```

文件：`SDALR-main/model.py`，类：`ResNet18_1D`
```python
class ResNet18_1D(nn.Module):
    def __init__(self, in_channels, dropout=0.1):
        super(ResNet18_1D, self).__init__()
        self.in_channels = 64
        self.in_features = 512

        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)

    def _make_layer(self, out_channels, blocks, stride):
        layers = []
        layers.append(BasicBlock1D(self.in_channels, out_channels, stride))
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(BasicBlock1D(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        # 如果输入形状为 [batch_size, seq_length]，增加通道维度
        if x.dim() == 2:
            x = x.unsqueeze(1)

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avg_pool(out)
        out = out.view(out.size(0), -1)
        out = self.dropout(out)
        return out
```

## F. 模块到代码的快速对应
- 这一节可当“论文阅读索引”：先按论文模块定位，再跳到上面 A-E 对应完整代码。
- MVP（多视角预测）: `obtain_label` + `process_inputs` + `check_columns`
- PLSC（原型引导伪标签）: `obtain_label` 中 `initc/cdist/threshold`
- URCL（可靠/不可靠分流）: `train_target` 中 `non_mask`、`classifier_loss`、`entropy_non_mask`
- AaD（聚合与分离）: `train_target` 中 `add_loss = (feature_loss + K*neg_pred_loss)*aad_par`
- 联合目标: `train_target` 中 `final_loss = combined_loss + add_loss + entropy_loss`

## G. 超详细解读（论文语义 -> 代码执行）

### G1. 整体训练时间线（按真实执行顺序）
1. 源域阶段（`train_source`）：
   - 使用有标签源域数据训练 `netF/netB/netC`。
   - 通过验证集选最优权重，保存 `source_*.pt`、`source_C.pt`。
2. 目标域初始化（`train_target` 开始）：
   - 用 `read_model(..., model_path=source_logpt)` 加载源域最佳权重。
   - 初始时网络有判别能力，但对目标域分布存在偏移。
3. 目标域迭代训练：
   - 周期性调用 `obtain_label` 更新目标样本伪标签和可靠性（`-1` 表示不可靠）。
   - 在每个 batch 中按 `non_mask` 将可靠与不可靠样本分开；若当前 batch 全不可靠（或 batch size=1），代码会直接跳过更新。
   - 组合三部分损失：分类监督 `classifier_loss` + 聚合分离 `add_loss` + 熵项 `entropy_loss`。
4. 目标域验证与保存：
   - 定期评估 `dset_loaders['val']`，刷新最优权重到 `output_tar_logpt/source_*.pt` 与 `output_tar_logpt/source_C.pt`。
   - 训练末尾加载最优模型，在目标测试集上给最终精度矩阵。

### G2. 伪标签模块 `obtain_label` 的逐步语义（最关键）

#### 第 1 步：多视角预测（MVP）
- 代码：`process_type = ["reverse", "mask", "shift", "none"]`
- 作用：同一样本生成 4 个“观测视角”，缓解单次预测偶然性。
- 输出：
  - `fea_bank`: 每个样本的特征向量（来自 `netF/netB` 输出）。
  - `score_bank`: 分类器 softmax 输出（每类概率）。
  - `label_bank`: 数据集真值标签（仅用于离线评估，不参与目标训练监督）。

#### 第 2 步：原型细化（PLSC）
- 初始化：`aff_bank = NP_score_bank`（以 soft 分配作为初始类归属权重）。
- 原型更新：
  - `initc = aff_bank.T.dot(NP_fea_bank) / (sum(aff_bank)+eps)`。
  - 含义：每类原型 = 该类软权重加权平均特征。
- 标签重估：
  - `dd = cdist(NP_fea_bank, initc, args.distance)`。
  - `now_predictions = argmin(dd)`（离哪个原型最近就临时归到哪一类）。
- 可靠性筛选：
  - `min_distances = dd.min(axis=1)`。
  - `close_samples_indices = where(min_distances > threshold)`。
  - 含义：离任何原型都不够近 -> 不可靠。
- 迭代策略：
  - 可靠样本用 one-hot 强分配；
  - 不可靠样本保留 softmax 分配（避免错误硬标签放大）。
  - 循环 2 次得到更稳定伪标签。

#### 第 3 步：不可靠标记与多视角投票
- 单视角内部：`now_predictions[close_samples_indices] = -1`。
- 多视角融合：`tools.check_columns(prediction_bank)`。
  - 若某类别在列内票数超过阈值（多数一致）则采用该类别；
  - 否则置 `-1`。
- 语义：只有跨增强视角“稳定一致”的样本才进入可靠集合。

#### 第 4 步：类别补样（`text.kk`）
- 背景：可靠样本筛后，类别数可能严重不均衡。
- 处理：给样本少的类别做扩增（`reverse/shift`），拼回训练 loader。
- 目标：减少后续分类损失被“多数类”主导的问题。

### G3. 目标训练 `train_target` 中每个损失项的作用

#### 1) `classifier_loss`（可靠样本监督）
- 条件：仅对 `non_mask == True` 的样本计算。
- 形式：标签平滑交叉熵（`CrossEntropyLabelSmooth`）。
- 作用：让可靠伪标签提供可用监督信号，直接拉开决策边界。

#### 2) `add_loss`（AaD 聚合与分离）
- `feature_loss`：通常对应“类内更紧凑/局部一致性”趋势。
- `neg_pred_loss`：抑制负类混淆，增强类间分离。
- 组合：`add_loss = (feature_loss + K * neg_pred_loss) * aad_par`。
- 作用：从特征空间结构层面补强，仅靠 CE 难以约束的几何关系。

#### 3) `entropy_loss`（信息最大化 + 分流）
- 可靠样本：`entropy_mask` 倾向最小化（输出更确定）。
- 不可靠样本：`entropy_non_mask` 在总式中以负号进入，整体倾向提高其熵，抑制过度自信；但当 batch 全不可靠时该 batch 会被 `continue` 跳过，不会执行参数更新。
- 类别平衡：`softmax_log_term` 对 batch 均值分布施加约束，避免预测坍塌到少数类。
- 组合：`entropy_loss = entropy_mask - entropy_non_mask - softmax_log_term`。

#### 4) 总目标
- `final_loss = combined_loss + add_loss + entropy_loss`
- 语义：同时优化“判别性（CE）+ 结构性（AaD）+ 不确定性管理（IM）”。

### G4. 关键张量与形状（阅读代码时最容易卡住的点）
- `inputs_test`: `[B, L]` 或 `[B, 1, L]`（1D 信号）。
- `feature_test`: `[B, D]`（经过 `netF/netB` 后的特征）。
- `outputs_test`: `[B, C]`（logits）。
- `softmax_out`: `[B, C]`（类别概率）。
- `mem_label`: `[N_train]`（全训练集缓存伪标签，取值 `0..C-1` 或 `-1`）。
- `tar_idx`: 当前 batch 在整体目标训练集中的索引，用于查 `mem_label[tar_idx]`。
- `non_mask`: `[B]` 的布尔向量，`True` 表示可靠样本。

### G5. 公式到代码的精细映射（便于论文逐式核对）
1. 多视角增强（Eq.(2)）：
   - 代码入口：`process_inputs`；
   - 代码调用：`obtain_bank(..., process_type)`。
2. 原型估计（Eq.(3)）：
   - 代码：`initc = aff_bank.T.dot(NP_fea_bank) / ...`。
3. 样本到原型距离与重标注（Eq.(4)-(5)）：
   - 代码：`dd = cdist(...)` + `argmin` + `threshold` 筛选。
4. 多视角一致性决策（Eq.(6)-(7)）：
   - 代码：`check_columns(prediction_bank)` 多数投票。
5. 可靠/不可靠分流优化（3.4.2-3.4.6）：
   - 代码：`non_mask` 分支 + `classifier_loss` + `entropy_loss` + `add_loss`。

### G6. 为什么这套实现能降低负迁移（机制解释）
- 传统自训练风险：错误高置信伪标签会被反复强化，导致模型偏差累积。
- 本实现的抑制机制：
  - 多视角一致性先过滤一次；
  - 原型距离阈值再过滤一次；
  - 训练时不可靠样本不进 CE，而走高熵约束；
  - 类别均衡项与补样机制减少类塌陷。
- 因而模型更新更依赖“稳定正确信号”，弱化“高置信错误信号”。

### G7. 参数对行为的直接影响（调参优先级）
- `threshold`（高优先级）：
  - 大：更严格，可靠样本更少但更干净；
  - 小：更宽松，样本更多但噪声更高。
- `cls_par`：
  - 大：更依赖伪标签监督；
  - 小：更依赖结构/熵项，收敛会更慢但噪声鲁棒可能更好。
- `ent_par`：
  - 大：熵相关约束更强，能抑制过度自信但可能伤及可分性。
- `aad_par`：
  - 大：特征结构约束更强，类别边界可能更清晰，但过大可能训练不稳。
- `epsilon/smooth`：
  - 控制数值稳定与标签平滑强度，影响早期训练稳定性。

### G8. 结果解读与排错清单（实操）
1. 若 `-1` 比例过高：
   - 先检查 `threshold` 是否过大；
   - 再看增强是否过强导致跨视角不一致。
2. 若准确率前期升、后期掉：
   - 检查 `cls_par` 是否过大导致伪标签噪声被放大；
   - 检查 `ent_par` 是否过小（对不可靠样本约束不够）。
3. 若类别精度极不均衡：
   - 检查 `kk` 补样后的类别计数；
   - 检查 `softmax_mean` 分布是否长期偏向少数类别。
4. 若训练震荡明显：
   - 先降学习率或 `aad_par`；
   - 确认 batch 内可靠样本数量不是长期过低。

### G9. 建议的对照阅读路径（最省时间）
1. 先读 `C` 节 `train_target`，理解总损失怎么拼起来。
2. 回到 `B` 节 `obtain_label`，理解 `mem_label` 怎么来。
3. 再读 `D` 节损失定义，确认每一项的符号和方向。
4. 最后看 `A/E` 节，补齐预训练和模型装配细节。

## H. 论文原文引用增补（按章节对照）

> 说明：本节专门补“论文内容引用”，用于和上面的完整代码逐段对照阅读。引用以短句为主，后接中文解读与代码锚点。

### H1. Abstract / Introduction 对照

论文短引（原文）：
- "Source-free domain adaptation ... has been gaining increasing attention."
- "This paper proposes the source-free domain adaptation based on label reliability (SDALR) framework."
- "incorrect pseudo labels can significantly impact model performance."

中文解读：
- 论文开宗明义：问题设置是 SFDA（只能用源模型、不能看源数据）。
- 论文给出的核心改进点是“标签可靠性驱动”的目标域训练框架。
- 论文明确指出伪标签噪声是关键痛点，因此后续模块都围绕“先筛可靠性，再分流优化”。

代码锚点：
- 框架主流程：`tar_adaptation_RES_PU.py` 的 `obtain_label` + `train_target`。
- 噪声抑制机制：`non_mask` 分流与 `-1` 不可靠标记。

### H2. Section 3.3（源域预训练）对照

论文短引（原文）：
- "The source model is pre-trained on the source domain data."
- "the source model ... consisting of the feature extractor G and classifier H."

中文解读：
- 论文把源域阶段定义为“仅监督预训练”，输出可迁移参数（`G/H` 对应代码里的特征提取器与分类头）。
- 目标域阶段不再访问源数据，只加载源域权重。

代码锚点：
- 训练与保存：`src_pretrain_RES_PU.py::train_source`。
- 加载与迁移：`tools.py::read_model(model_path=...)`。

### H3. Section 3.4.1 + Eq.(2)-(7)（伪标签与可靠性）对照

论文短引（原文）：
- "we use four sample transformations to augment the samples."
- "The pseudo-label of the sample x is generated by Eq. (5)."
- "A voting strategy based on consistency is used ..."
- "samples with low confidence are assigned unreliable pseudo-labels."

中文解读：
- Eq.(2) 对应多视角增强：同一样本在不同变换下得到多次预测。
- Eq.(3)-(5) 对应原型细化与距离重标注：用类原型约束伪标签，而不是只看单次 softmax 最大值。
- Eq.(6)-(7) 对应一致性投票：跨视角一致才进入可靠集合。
- 低可靠样本不强行打标签，而是置 `-1`。

代码锚点：
- 4 种变换：`obtain_label` 的 `process_type`。
- 变换实现：`tools.py::process_inputs`。
- 原型/距离：`initc`、`cdist`、`argmin`、`threshold`。
- 一致性投票：`tools.py::check_columns`。

### H4. Section 3.4.2（不可靠样本训练）对照

论文短引（原文）：
- "samples with low credibility are input into two objective functions."
- "unreliable sample output maximization entropy objective function."

中文解读：
- 不可靠样本不参与伪标签 CE 监督。
- 在包含可靠样本的 batch 中，代码通过不可靠样本熵项抑制过度自信；若当前 batch 全不可靠则直接跳过该 batch（`continue`）。

代码锚点：
- 不可靠分流：`non_mask = mem_label[tar_idx] != -1`。
- 不可靠熵项：`entropy_non_mask = loss.Entropy(softmax_out[~non_mask]).mean()`。

### H5. Section 3.4.3（可靠样本训练）对照

论文短引（原文）：
- "samples with high credibility are input into pseudo-label supervision objective function."
- "aggregation and dispersion (AaD) objective function."

中文解读：
- 可靠样本走“伪标签监督 + 特征结构优化”双目标。
- 论文中的 AaD 对应“类内聚合 + 类间分离”的特征空间几何约束。

代码锚点：
- 伪标签监督：`classifier_loss`（`CrossEntropyLabelSmooth`）。
- AaD：`feature_loss`、`neg_pred_loss`、`add_loss`。

### H6. Section 3.4.4（联合目标）对照

论文短引（原文）：
- "global objective function can be expressed as ..."
- "The objective function updates model by Eq. (15)."

中文解读：
- 论文把可靠/不可靠两路目标统一成总损失，单次反传联合更新参数。
- 代码中对应 `final_loss` 的三项组合并执行 `backward + step`。

代码锚点：
- 总损失：`final_loss = combined_loss + add_loss + entropy_loss`。
- 参数更新：`final_loss.backward(); optimizer.step()`。

### H7. 实验与结论引用增补（Section 4/5）

论文短引（原文）：
- "the average accuracy of SDALR on the PU dataset is 78.13% ..."
- "improves by 4.03% over the second-best method."
- "the average accuracy of SDALR ... on the JNU dataset is 93.10% ..."
- "improves by 1.92% over the second-best method."

中文解读：
- 论文报告在 PU/JNU 两套数据上都超过对比方法，且在 PU 上优势更明显。
- 这与方法定位一致：当跨域偏移较大、伪标签噪声更显著时，可靠性分流机制收益更大。

补充到代码阅读的意义：
- 你在看 `obtain_label` 与 `train_target` 时，可以把论文的性能提升归因回三个具体实现点：
  1. 多视角一致性伪标签（降低伪标签方差）
  2. `-1` 不可靠分流（降低错误监督）
  3. AaD + 熵项联合（提升结构判别性与泛化）
