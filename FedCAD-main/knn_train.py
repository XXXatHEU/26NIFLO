# -*- coding: utf-8 -*-
"""
联邦训练脚本（方法内联版，便于在 FedKDDC 项目中单独使用）

- 本地更新：Learner.fit_epochs（按 knn 项目风格）
- 全局聚合：average_learners 实现的 FedAvg
- 数据、攻击、测试：沿用 FedKDDC 工程里的 prepare_data / attack / test
- 额外记录：
    * pre/post personalized / generalized / local-minority（只统计 benign 客户端）
    * mean_best_personalized（benign 客户端历史最好）
    * 每轮开始/结束时间 + 写 txt 日志

注意：这里已经把 knn 项目里的 Learner / accuracy / get_optimizer /
get_lr_scheduler / average_learners / copy_model 都内联到本文件里，
不用再从 learners.*, utils.* 导入。
"""

import copy
import random
import time
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from config import get_args
from model import simplecnn, textcnn, fashioncnn
from prepare_data import get_dataloader
from test import compute_acc, compute_local_test_accuracy, compute_acc_on_class_subset
from attack import manipulate_gradient

from torch.utils.data import Dataset, DataLoader


# =====================================================================
#            1. metrics.accuracy （来自 knn 项目 utils.metrics）
# =====================================================================

def accuracy(y_pred, y):
    """
    多分类准确率：和 knn 项目中的实现保持一致。
    """
    _, predicted = torch.max(y_pred, 1)
    correct = (predicted == y).float()
    acc = correct.sum()
    return acc


# =====================================================================
#      2. 优化器 & 学习率调度（精简版 get_optimizer / get_lr_scheduler）
# =====================================================================

def get_optimizer(optimizer_name, model, lr_initial, mu=0.0):
    """
    与 knn 项目的接口保持一致，只保留常用的 'sgd' / 'adam' 两种。
    如果你以后真的要用 prox_sgd，再补充即可。
    """
    if optimizer_name.lower() == "sgd":
        opt = optim.SGD(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr_initial,
            momentum=0.9,
            weight_decay=mu,
        )
    elif optimizer_name.lower() == "adam":
        opt = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr_initial,
            weight_decay=mu,
        )
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    return opt


def get_lr_scheduler(optimizer, scheduler_name="none", n_rounds=1):
    """
    精简版学习率调度器：
    - "none"：不使用调度器，返回 None
    - 其它策略如果需要可以再扩展
    """
    scheduler_name = (scheduler_name or "none").lower()
    if scheduler_name == "none":
        return None
    else:
        # 先留个兜底：目前不使用复杂 scheduler
        raise ValueError(f"Unsupported lr_scheduler: {scheduler_name}")


# =====================================================================
#                       3. Learner（精简版本）
# =====================================================================

class Learner:
    """
    精简版 Learner：
    - 只保留本次联邦实验需要的核心功能：
        * __init__
        * fit_epoch
        * fit_epochs
        * evaluate_iterator（用于调试/扩展时可用）
    - 其它复杂功能（如 MAML、cluster 等）在这里不需要，就省略了。
    """

    def __init__(
        self,
        model,
        criterion,
        metric,
        device,
        optimizer=None,
        lr_scheduler=None,
        is_binary_classification=False,
    ):
        self.model = model
        self.criterion = criterion
        self.metric = metric
        self.device = device

        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

        self.is_binary_classification = is_binary_classification

        self.model.to(self.device)

    # -------- 单轮本地训练 --------
    def fit_epoch(self, iterator, weights=None, frozen_modules=None):
        """
        参考 knn 项目中最后一个 fit_epoch 版本做的精简：
        - DataLoader 返回 (x, y, indices)
        - loss 使用 CrossEntropyLoss(reduction="none")
        - 如果不给 weights，就用普通 mean CE
        """

        if frozen_modules is None:
            frozen_modules = []

        self.model.train()

        global_loss = 0.0
        global_metric = 0.0
        n_samples = 0

        for batch in iterator:
            # 期望 batch = (x, y, idx)
            if len(batch) == 3:
                x, y, indices = batch
            else:
                # 保险起见，如果只返回 (x, y)，就造个假的 indices
                x, y = batch
                indices = torch.arange(y.size(0))

            x = x.to(self.device)
            y = y.to(self.device)

            n_samples += y.size(0)

            self.optimizer.zero_grad()

            # 假定 model 返回 (logits, features)；如果只返回 logits，也兼容
            out = self.model(x)
            if isinstance(out, tuple):
                y_pred, _ = out
            else:
                y_pred = out

            loss_vec = self.criterion(y_pred, y)  # [B]，reduction="none"

            if weights is not None:
                # sample-wise 权重（本实验中一般不会用到）
                w = weights[indices].to(self.device)
                loss = (loss_vec * w).mean()
            else:
                loss = loss_vec.mean()

            loss.backward()

            # 冻结的一些模块不更新
            for frozen_module in frozen_modules:
                frozen_module.zero_grad()

            self.optimizer.step()

            global_loss += loss.item() * y.size(0)
            global_metric += self.metric(y_pred, y).item()

        if n_samples == 0:
            return 0.0, 0.0

        return global_loss / n_samples, global_metric / n_samples

    # -------- 多轮 epoch 训练 --------
    def fit_epochs(self, iterator, n_epochs=1, weights=None, verbose=False, frozen_modules=None):
        """
        与 knn 项目中的 fit_epochs 接口保持一致（精简实现）：
        - 简单地调用多次 fit_epoch
        - 如有 lr_scheduler，则每个 epoch 后 step 一次
        """
        for epoch in range(n_epochs):
            loss, metric = self.fit_epoch(
                iterator=iterator,
                weights=weights,
                frozen_modules=frozen_modules,
            )
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

            if verbose:
                print(f"[Learner] epoch {epoch} | loss={loss:.4f}, metric={metric:.4f}")

    # 可选：评估一个 DataLoader（只返回平均 loss / acc）
    def evaluate_iterator(self, iterator):
        self.model.eval()
        total_loss = 0.0
        total_metric = 0.0
        n_samples = 0

        with torch.no_grad():
            for batch in iterator:
                if len(batch) == 3:
                    x, y, _ = batch
                else:
                    x, y = batch

                x = x.to(self.device)
                y = y.to(self.device)

                out = self.model(x)
                if isinstance(out, tuple):
                    y_pred, _ = out
                else:
                    y_pred = out

                loss_vec = self.criterion(y_pred, y)
                loss = loss_vec.mean()

                total_loss += loss.item() * y.size(0)
                total_metric += self.metric(y_pred, y).item()
                n_samples += y.size(0)

        if n_samples == 0:
            return 0.0, 0.0

        return total_loss / n_samples, total_metric / n_samples


# =====================================================================
#               4. FedAvg 聚合：average_learners / copy_model
# =====================================================================

def average_learners(
        learners,
        target_learner,
        weights=None,
        average_params=True,
        average_gradients=False,
):
    """
    精简版 FedAvg：
    - learners: List[Learner]
    - target_learner: Learner，用于承载聚合后的全局模型
    - weights: tensor，长度等于 learners 数量，和为 1（按样本数）
    - average_params=True, average_gradients=False（与当前用法一致）

    功能等价于 knn 项目中的 average_learners 在我们这个调用场景下的行为。
    """
    if not average_params and not average_gradients:
        return

    n_learners = len(learners)
    if weights is None:
        weights = torch.ones(n_learners, dtype=torch.float32, device=target_learner.device) / n_learners

    # 取得 target 的 state_dict，并在其上做加权平均
    target_state_dict = target_learner.model.state_dict(keep_vars=True)

    for key in target_state_dict:
        param_t = target_state_dict[key]
        # 只对浮点型参数做平均，其它（如 running_mean）保持为第一个客户端的
        if not torch.is_floating_point(param_t.data):
            # 非浮点的直接拷第一个 learner 的对应值
            param_t.data.copy_(learners[0].model.state_dict()[key].data)
            continue

        # 先清零，再累加
        param_t.data.zero_()
        for w, learner in zip(weights, learners):
            state_dict = learner.model.state_dict(keep_vars=True)
            param_t.data += w * state_dict[key].data.clone()

    # 加载回模型
    target_learner.model.load_state_dict(target_state_dict)


def copy_model(target, source):
    """
    简单版参数拷贝：source -> target（nn.Module）
    """
    target.load_state_dict(source.state_dict())


# =====================================================================
#             5. IndexedDataset：给 DataLoader 加一个 index 维度
# =====================================================================

class IndexedDataset(Dataset):
    """
    把原来只返回 (x, y) 的 dataset 包一层，变成 (x, y, idx)，
    这样就能直接用 Learner.fit_epoch(s)（与 knn 项目形式一致）。
    """
    def __init__(self, base_ds):
        self.base = base_ds

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        return x, y, idx


# =====================================================================
#       6. 构造 Learner（对应 knn 项目中的 build_learner 思路）
# =====================================================================

def build_learner(model_fn, n_classes, device, args, n_rounds):
    """
    构造一个和 knn 项目里完全一致风格的 Learner：
    - CrossEntropyLoss(reduction="none")
    - accuracy 指标（上面定义的 accuracy）
    - optimizer: get_optimizer
    - lr_scheduler: get_lr_scheduler
    """
    model = model_fn(n_classes).to(device)

    criterion = nn.CrossEntropyLoss(reduction="none").to(device)
    metric = accuracy

    optimizer = get_optimizer(
        optimizer_name=args.optimizer,
        model=model,
        lr_initial=args.lr,
        mu=getattr(args, "lamda", 0.0),
    )

    lr_scheduler = get_lr_scheduler(
        optimizer=optimizer,
        scheduler_name=getattr(args, "lr_scheduler", "none"),
        n_rounds=n_rounds,
    )

    learner = Learner(
        model=model,
        criterion=criterion,
        metric=metric,
        device=device,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        is_binary_classification=False,
    )
    return learner


# =====================================================================
#     7. 一轮本地训练 + pre/post 测试（完全使用 Learner 的本地更新）
# =====================================================================

def local_train_knn_style_with_metrics(
    args,
    round_idx,
    client_ids,
    client_learners,
    global_learner,
    indexed_train_local_dls,
    val_local_dls,
    test_dl,
    data_distributions,
    best_val_acc_list,
    best_test_acc_list,
    benign_client_list,
    client_local_minority,
):
    """
    一轮本地训练 + pre/post 测试：
    - 先把 global_learner 的参数拷到所有客户端
    - 每个客户端用 Learner.fit_epochs 在本地 train dl 上跑 num_local_iterations 轮 epoch
    - 训练前后，完全按你原来的 test.py 流程算：
        * compute_acc
        * compute_local_test_accuracy
        * compute_acc_on_class_subset
    """

    # ---------- 统计容器 ----------
    pre_personalized_acc_list = []
    post_personalized_acc_list = []

    pre_generalized_acc_list = []
    post_generalized_acc_list = []

    pre_local_minority_list = []
    post_local_minority_list = []

    # ---------- 先把当前 global 参数同步到每个客户端 ----------
    for cid in client_ids:
        copy_model(target=client_learners[cid].model, source=global_learner.model)

    # ---------- 对每个客户端：pre-test -> 本地训练 -> post-test ----------
    for cid in client_ids:
        learner = client_learners[cid]
        net = learner.model
        train_local_dl = indexed_train_local_dls[cid]
        data_distribution = data_distributions[cid]

        # ===== 1) pre-test（只统计 benign 客户端） =====
        if cid in benign_client_list:
            local_val_dl = val_local_dls[cid]
            local_minority_classes = sorted(list(client_local_minority.get(cid, [])))

            val_acc = compute_acc(net, local_val_dl)
            personalized_test_acc, generalized_test_acc = \
                compute_local_test_accuracy(net, test_dl, data_distribution)
            local_minority_acc_pre = compute_acc_on_class_subset(
                net, test_dl, local_minority_classes
            )

            if val_acc > best_val_acc_list[cid]:
                best_val_acc_list[cid] = val_acc
                best_test_acc_list[cid] = personalized_test_acc

            pre_personalized_acc_list.append(personalized_test_acc)
            pre_generalized_acc_list.append(generalized_test_acc)
            pre_local_minority_list.append(local_minority_acc_pre)

            print(
                '>> Client {} test1 | (Pre) Val Acc: {:.5f} | '
                'Personalized(本地): {:.5f} | Global Test Acc: {:.5f} | '
                'Local Minority Acc(Test): {:.5f}'.format(
                    cid, val_acc, personalized_test_acc, generalized_test_acc, local_minority_acc_pre
                )
            )

        # ===== 2) 本地训练：完全用 Learner.fit_epochs（KNN 方法） =====
        learner.model.train()
        learner.fit_epochs(
            iterator=train_local_dl,
            n_epochs=args.num_local_iterations,
            verbose=False,
        )

        # ===== 3) post-test（只统计 benign 客户端） =====
        if cid in benign_client_list:
            local_val_dl = val_local_dls[cid]
            local_minority_classes = sorted(list(client_local_minority.get(cid, [])))

            val_acc = compute_acc(net, local_val_dl)
            personalized_test_acc, generalized_test_acc = \
                compute_local_test_accuracy(net, test_dl, data_distribution)
            local_minority_acc_post = compute_acc_on_class_subset(
                net, test_dl, local_minority_classes
            )

            if val_acc > best_val_acc_list[cid]:
                best_val_acc_list[cid] = val_acc
                best_test_acc_list[cid] = personalized_test_acc

            post_personalized_acc_list.append(personalized_test_acc)
            post_generalized_acc_list.append(generalized_test_acc)
            post_local_minority_list.append(local_minority_acc_post)

            print(
                '>> Client {} test2 | (Post) Val Acc: {:.5f} | '
                'Personalized(本地): {:.5f} | Global Test Acc: {:.5f} | '
                'Local Minority Acc(Test): {:.5f}'.format(
                    cid, val_acc, personalized_test_acc, generalized_test_acc, local_minority_acc_post
                )
            )

    # ---------- 汇总本轮指标 ----------
    if len(pre_personalized_acc_list) > 0:
        mean_pre_personalized = float(np.mean(pre_personalized_acc_list))
        mean_pre_generalized = float(np.mean(pre_generalized_acc_list))
        mean_pre_local_minority = float(np.mean(pre_local_minority_list))
    else:
        mean_pre_personalized = 0.0
        mean_pre_generalized = 0.0
        mean_pre_local_minority = 0.0

    if len(post_personalized_acc_list) > 0:
        mean_post_personalized = float(np.mean(post_personalized_acc_list))
        mean_post_generalized = float(np.mean(post_generalized_acc_list))
        mean_post_local_minority = float(np.mean(post_local_minority_list))
    else:
        mean_post_personalized = 0.0
        mean_post_generalized = 0.0
        mean_post_local_minority = 0.0

    return (
        mean_pre_personalized,
        mean_post_personalized,
        mean_pre_generalized,
        mean_post_generalized,
        mean_pre_local_minority,
        mean_post_local_minority,
    )


# =====================================================================
#                             8. 主 程 序
# =====================================================================

def main():
    now = int(time.time())
    timeArray = time.localtime(now)
    timestr = "{}-{:02d}-{:02d}_{:02d}-{:02d}-{:02d}".format(
        timeArray[0], timeArray[1], timeArray[2],
        timeArray[3], timeArray[4], timeArray[5]
    )
    print(timestr)

    args, cfg = get_args()
    print(args)

    # ---------- 随机数种子 ----------
    seed = args.init_seed
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------- 客户端列表 ----------
    party_list = [i for i in range(args.n_parties)]
    party_list_rounds = [party_list for _ in range(args.comm_round)]  # 默认 all-in

    # ---------- benign / 攻击 客户端 ----------
    benign_client_list = random.sample(
        party_list, int(args.n_parties * (1 - args.attack_ratio))
    )
    benign_client_list.sort()
    print(f'>> -------- Benign clients: {benign_client_list} --------')

    # ---------- 数据加载 ----------
    train_local_dls, val_local_dls, test_dl, net_dataidx_map, \
        traindata_cls_counts, data_distributions = get_dataloader(args)

    # ---------- 为 Learner 准备带 index 的训练 DataLoader ----------
    indexed_train_local_dls = []
    for cid, base_dl in enumerate(train_local_dls):
        base_ds = base_dl.dataset
        idx_ds = IndexedDataset(base_ds)
        new_dl = DataLoader(
            idx_ds,
            batch_size=base_dl.batch_size,
            shuffle=True,
            num_workers=getattr(base_dl, "num_workers", 0),
            drop_last=False,
        )
        indexed_train_local_dls.append(new_dl)

    # ---------- 统计每个客户端的“本地少数类” ----------
    num_classes = cfg["classes_size"]
    client_local_minority = {}
    num_clients = traindata_cls_counts.shape[0]

    for cid in range(num_clients):
        counts_vec = traindata_cls_counts[cid].astype(np.int64)
        mask_nonzero = counts_vec > 0
        if mask_nonzero.sum() == 0:
            client_local_minority[cid] = set()
            continue
        local_mean = counts_vec[mask_nonzero].mean()
        local_minority_classes = np.where(
            (counts_vec > 0) & (counts_vec < local_mean)
        )[0]
        client_local_minority[cid] = set(local_minority_classes)

    # ---------- 选择模型结构 ----------
    if args.dataset in ["cifar10", "cifar100", "svhn"]:
        model_fn = simplecnn
    elif args.dataset == "fashionMnist":
        model_fn = fashioncnn
    elif args.dataset == "yahoo_answers":
        model_fn = textcnn
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    n_classes = cfg["classes_size"]

    # ---------- 构建 global_learner + 各客户端 Learner ----------
    global_learner = build_learner(
        model_fn=model_fn,
        n_classes=n_classes,
        device=device,
        args=args,
        n_rounds=cfg["comm_round"],
    )

    client_learners = []
    best_val_acc_list = []
    best_test_acc_list = []

    for cid in range(cfg["client_num"]):
        learner = build_learner(
            model_fn=model_fn,
            n_classes=n_classes,
            device=device,
            args=args,
            n_rounds=cfg["comm_round"],
        )
        # 初始参数：完全拷贝 global
        copy_model(target=learner.model, source=global_learner.model)

        client_learners.append(learner)
        best_val_acc_list.append(0.0)
        best_test_acc_list.append(0.0)

    # ---------- FedAvg 权重（按样本数归一化） ----------
    clients_n_samples = np.array(
        [len(net_dataidx_map[cid]) for cid in range(cfg["client_num"])],
        dtype=np.float32,
    )
    clients_weights = torch.tensor(
        clients_n_samples / clients_n_samples.sum(),
        dtype=torch.float32,
        device=device,
    )

    # ---------- 每轮指标记录 ----------
    round_mean_pre_personalized = []
    round_mean_post_personalized = []
    round_mean_pre_generalized = []
    round_mean_post_generalized = []
    round_mean_pre_local_minority = []
    round_mean_post_local_minority = []
    round_mean_best_personalized = []
    round_start_times = []
    round_end_times = []

    # ====================== 通信轮主循环 ======================
    for round_idx in range(cfg["comm_round"]):
        party_list_this_round = party_list_rounds[round_idx]  # 这里默认 all-in
        round_start_time = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
        print(f"这一轮开始时间为 {round_start_time}")
        round_start_times.append(round_start_time)

        # ---------- 本轮训练前，保存一份参数用于攻击模块 ----------
        nets_this_round = {cid: client_learners[cid].model for cid in party_list_this_round}
        nets_param_start = {cid: copy.deepcopy(client_learners[cid].model) for cid in party_list_this_round}

        # ---------- 本地训练 + pre/post 测试 ----------
        (
            mean_pre_personalized,
            mean_post_personalized,
            mean_pre_generalized,
            mean_post_generalized,
            mean_pre_local_minority,
            mean_post_local_minority,
        ) = local_train_knn_style_with_metrics(
            args=args,
            round_idx=round_idx,
            client_ids=party_list_this_round,
            client_learners=client_learners,
            global_learner=global_learner,
            indexed_train_local_dls=indexed_train_local_dls,
            val_local_dls=val_local_dls,
            test_dl=test_dl,
            data_distributions=data_distributions,
            best_val_acc_list=best_val_acc_list,
            best_test_acc_list=best_test_acc_list,
            benign_client_list=benign_client_list,
            client_local_minority=client_local_minority,
        )

        # ---------- 攻击 ----------
        manipulate_gradient(
            args,
            None,
            nets_this_round,
            benign_client_list,
            nets_param_start,
        )

        # ---------- FedAvg 聚合 ----------
        learners_subset = [client_learners[cid] for cid in party_list_this_round]
        agg_weights = clients_weights[party_list_this_round]  # all-in

        average_learners(
            learners=learners_subset,
            target_learner=global_learner,
            weights=agg_weights,
            average_params=True,
            average_gradients=False,
        )

        # ---------- 把新的 global 参数同步回所有客户端 ----------
        for learner in client_learners:
            copy_model(target=learner.model, source=global_learner.model)

        # ---------- 本轮结束时间 ----------
        round_end_time = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
        print(f"这一轮结束的时间 {round_end_time}")
        round_end_times.append(round_end_time)

        # ---------- 统计历史 best personalized（只对 benign 客户端） ----------
        if len(benign_client_list) > 0:
            mean_best_personalized = float(
                np.array(best_test_acc_list)[np.array(benign_client_list)].mean()
            )
        else:
            mean_best_personalized = 0.0

        round_mean_pre_personalized.append(mean_pre_personalized)
        round_mean_post_personalized.append(mean_post_personalized)
        round_mean_pre_generalized.append(mean_pre_generalized)
        round_mean_post_generalized.append(mean_post_generalized)
        round_mean_pre_local_minority.append(mean_pre_local_minority)
        round_mean_post_local_minority.append(mean_post_local_minority)
        round_mean_best_personalized.append(mean_best_personalized)

        print(
            '>> (Current) Round {} | Local Per (Mean Best Personalized, benign): {:.5f}'.format(
                round_idx, mean_best_personalized
            )
        )
        print(
            '>> [Stats]  Round {} | '
            'Mean Personalized (pre/post): {:.5f} / {:.5f} | '
            'Mean Generalized (pre/post): {:.5f} / {:.5f} | '
            'Mean LocalMinority (pre/post): {:.5f} / {:.5f}'.format(
                round_idx,
                mean_pre_personalized, mean_post_personalized,
                mean_pre_generalized, mean_post_generalized,
                mean_pre_local_minority, mean_post_local_minority,
            )
        )
        print('-' * 80)

    # ====================== 写日志文件 ======================
    log_filename = f"fedavg_knnstyle_metrics_{args.dataset}_{timestr}.txt"
    with open(log_filename, "w") as f:
        f.write(
            "round,"
            "mean_pre_personalized,"
            "mean_post_personalized,"
            "mean_pre_generalized,"
            "mean_post_generalized,"
            "mean_pre_local_minority,"
            "mean_post_local_minority,"
            "mean_best_personalized,"
            "round_start_time,"
            "round_end_time,\n"
        )
        for r in range(cfg["comm_round"]):
            f.write(
                "{},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{},{}\n".format(
                    r,
                    round_mean_pre_personalized[r],
                    round_mean_post_personalized[r],
                    round_mean_pre_generalized[r],
                    round_mean_post_generalized[r],
                    round_mean_pre_local_minority[r],
                    round_mean_post_local_minority[r],
                    round_mean_best_personalized[r],
                    round_start_times[r],
                    round_end_times[r],
                )
            )

    print(f">> Training finished. Metrics saved to {log_filename}")


if __name__ == "__main__":
    main()
