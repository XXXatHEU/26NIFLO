# -*- coding: utf-8 -*-
"""
pFedMe training script with FedKDDC-style evaluation and logging.
严格按 pFedMe 思路实现训练 + 聚合，
测试 / 日志 结构对齐你现在的 FedKDDC 脚本。
"""

import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys

from torch.optim import Optimizer

from config import get_args
from utils import normal_aggregation
from test import compute_acc, compute_local_test_accuracy, compute_acc_on_class_subset
from model import simplecnn, textcnn, fashioncnn
from prepare_data import get_dataloader
from attack import *


# ==========================================================
# pFedMeOptimizer：内联版本（等价于原项目里的实现）
# ==========================================================
class pFedMeOptimizer(Optimizer):
    """
    和原项目等价的 pFedMeOptimizer：

    对每个参数 p 的更新为：
        p <- p - lr * ( grad + lamda * (p - localweight) + mu * p )

    其中 localweight 是当前客户端的个性化锚点（local_model 的参数）。
    """

    def __init__(self, params, lr=0.01, lamda=0.1, mu=0.001):
        if lr < 0.0:
            raise ValueError("Invalid learning rate: {}".format(lr))
        defaults = dict(lr=lr, lamda=lamda, mu=mu)
        super(pFedMeOptimizer, self).__init__(params, defaults)

    def step(self, local_weight_updated, closure=None):
        """
        local_weight_updated: 来自 local_model.parameters() 的拷贝列表
        """
        loss = None
        if closure is not None:
            loss = closure()

        # 锚点权重列表（v）
        weight_update = list(local_weight_updated)

        for group in self.param_groups:
            lr = group["lr"]
            lamda = group["lamda"]
            mu = group["mu"]

            for p, localweight in zip(group["params"], weight_update):
                if p.grad is None:
                    continue
                # grad + lamda*(p - v) + mu*p
                d_p = p.grad.data + lamda * (p.data - localweight.data) + mu * p.data
                # 不用 add_ 旧接口，直接手写更新，避免任何 warning
                p.data = p.data - lr * d_p

        # 返回当前参数列表（方便外面拿到 w_bar）
        return [p for group in self.param_groups for p in group["params"]], loss

    def update_param(self, local_weight_updated, closure=None):
        """
        原项目里还有一个把参数“硬拷贝为局部权重”的方法，
        这里一并保留（目前脚本用不到）。
        """
        loss = None
        if closure is not None:
            loss = closure()

        weight_update = list(local_weight_updated)
        for group in self.param_groups:
            for p, localweight in zip(group["params"], weight_update):
                p.data = localweight.data.clone()

        return [p for group in self.param_groups for p in group["params"]]


# ==========================================================
# 本地训练：pFedMe（Moreau Envelope 个性化）
# ==========================================================
def local_train_pFedMe(
    args,
    round_idx,
    nets_this_round,
    global_model,
    train_local_dls,
    val_local_dls,
    test_dl,
    data_distributions,
    best_val_acc_list,
    best_test_acc_list,
    benign_client_list,
    client_local_minority,
):
    """
    本地训练：pFedMe 算法

    - 完全对齐原 Repo 中 UserpFedMe.train 的更新方式：
        * 使用 pFedMeOptimizer： grad + lamda*(w - v) + mu*w
        * 每个本地“epoch”：对当前 batch 做 K 次个性化更新
        * 每个 epoch 结束后： v <- v - lamda * lr * (v - w_bar)

    - 测试 / 日志：沿用 FedKDDC 版本（pre/post test 结构保持）
    """
    print('training personalized models (pFedMe)')

    # 统计本轮 benign 客户端训练前/后 的平均指标
    pre_personalized_acc_list = []
    post_personalized_acc_list = []
    pre_generalized_acc_list = []
    post_generalized_acc_list = []
    pre_local_minority_list = []
    post_local_minority_list = []

    # 个性化学习率（若无则退化为 lr）
    personal_lr = getattr(args, "personal_lr", args.lr)

    # ---------- 1) 训练前：Pre-test ----------
    for net_id, net in nets_this_round.items():
        data_distribution = data_distributions[net_id]

        if net_id in benign_client_list:
            local_val_dl = val_local_dls[net_id]
            local_minority_classes = sorted(list(client_local_minority.get(net_id, [])))

            val_acc = compute_acc(net, local_val_dl)
            personalized_test_acc, generalized_test_acc = compute_local_test_accuracy(
                net, test_dl, data_distribution
            )
            local_minority_acc_pre = compute_acc_on_class_subset(
                net, test_dl, local_minority_classes
            )

            if val_acc > best_val_acc_list[net_id]:
                best_val_acc_list[net_id] = val_acc
                best_test_acc_list[net_id] = personalized_test_acc

            pre_personalized_acc_list.append(personalized_test_acc)
            pre_generalized_acc_list.append(generalized_test_acc)
            pre_local_minority_list.append(local_minority_acc_pre)

            print(
                '>> Client {} test1 | (Pre) Val Acc: {:.5f} | '
                'Personalized(全局): {:.5f} | Global Test Acc: {:.5f} | '
                'Local Minority Acc(Val): {:.5f}'.format(
                    net_id, val_acc, personalized_test_acc,
                    generalized_test_acc, local_minority_acc_pre
                )
            )

    # ---------- 2) 本地 pFedMe 更新 ----------
    criterion = nn.CrossEntropyLoss()
    use_cuda = torch.cuda.is_available()

    for net_id, local_model in nets_this_round.items():
        train_local_dl = train_local_dls[net_id]

        # working model：对应原 repo 里的 self.model（w）
        tmp_model = copy.deepcopy(local_model)

        if use_cuda:
            local_model.cuda()
            tmp_model.cuda()

        # 使用 pFedMeOptimizer（等价于原项目）
        optimizer = pFedMeOptimizer(
            tmp_model.parameters(),
            lr=personal_lr,
            lamda=args.lamda,  # mu 用默认 0.001
        )

        iterator = iter(train_local_dl)
        for it in range(args.num_local_iterations):
            try:
                x, target = next(iterator)
            except StopIteration:
                iterator = iter(train_local_dl)
                x, target = next(iterator)

            if use_cuda:
                x = x.cuda()
                target = target.cuda().long()
            else:
                target = target.long()

            # 当前个性化锚点 v：从 local_model.parameters() 拷贝
            local_anchor = [p.detach().clone() for p in local_model.parameters()]

            # ---------- K 步个性化更新（w） ----------
            for _ in range(args.K):
                optimizer.zero_grad()
                out = tmp_model(x)
                ce_loss = criterion(out, target)
                ce_loss.backward()

                personalized_params, _ = optimizer.step(local_anchor)
                # personalized_params 即当前 tmp_model 的参数列表（w_bar）

            # ---------- 外层更新：v <- v - lamda * lr * (v - w_bar) ----------
            with torch.no_grad():
                for p_bar, p_loc in zip(personalized_params, local_model.parameters()):
                    p_loc.data = p_loc.data - args.lamda * args.lr * (
                        p_loc.data - p_bar.data
                    )

        # 训练完成后，把 local_model 移回 CPU
        if use_cuda:
            local_model.to('cpu')
            tmp_model.to('cpu')

    # ---------- 3) 训练后：Post-test ----------
    for net_id, net in nets_this_round.items():
        data_distribution = data_distributions[net_id]

        if net_id in benign_client_list:
            local_val_dl = val_local_dls[net_id]
            local_minority_classes = sorted(list(client_local_minority.get(net_id, [])))

            val_acc = compute_acc(net, local_val_dl)
            personalized_test_acc, generalized_test_acc = compute_local_test_accuracy(
                net, test_dl, data_distribution
            )
            local_minority_acc_post = compute_acc_on_class_subset(
                net, test_dl, local_minority_classes
            )

            if val_acc > best_val_acc_list[net_id]:
                best_val_acc_list[net_id] = val_acc
                best_test_acc_list[net_id] = personalized_test_acc

            post_personalized_acc_list.append(personalized_test_acc)
            post_generalized_acc_list.append(generalized_test_acc)
            post_local_minority_list.append(local_minority_acc_post)

            print(
                '>> Client {} test2 | (Post) Val Acc: {:.5f} | '
                'Personalized(全局): {:.5f} | Global Test Acc: {:.5f} | '
                'Local Minority Acc(Val): {:.5f}'.format(
                    net_id, val_acc, personalized_test_acc,
                    generalized_test_acc, local_minority_acc_post
                )
            )

    # ---------- 4) 汇总当前轮的平均指标 ----------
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

    # 历史最佳 personalized 均值（只在 benign 客户端上算）
    if len(benign_client_list) > 0:
        mean_best_personalized = float(
            np.array(best_test_acc_list)[np.array(benign_client_list)].mean()
        )
    else:
        mean_best_personalized = 0.0

    return (
        mean_pre_personalized,
        mean_post_personalized,
        mean_pre_generalized,
        mean_post_generalized,
        mean_pre_local_minority,
        mean_post_local_minority,
        mean_best_personalized,
    )


# ==========================================================
# 主程序
# ==========================================================
if __name__ == "__main__":
    now = int(time.time())
    timeArray = time.localtime(now)
    timestr = "{}-{:02d}-{:02d}_{:02d}-{:02d}-{:02d}".format(
        timeArray[0], timeArray[1], timeArray[2],
        timeArray[3], timeArray[4], timeArray[5]
    )
    print(timestr)

    args, cfg = get_args()
    # 这些超参你可以先用默认，有需要再改成命令行参数
    args.lamda = 15          # pFedMe 的 λ
    args.K = 5               # pFedMe 内循环 K 步
    args.personal_lr = 0.01  # 个性化学习率
    print(args)

    seed = args.init_seed
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    random.seed(seed)

    party_list = [i for i in range(args.n_parties)]
    # 这里和 FedKDDC 一样，每一轮都用同一个 party_list（全选）
    party_list_rounds = [party_list for _ in range(args.comm_round)]

    # 良性客户端列表（和 FedKDDC 一样）
    benign_client_list = random.sample(
        party_list, int(args.n_parties * (1 - args.attack_ratio))
    )
    benign_client_list.sort()
    print(f'>> -------- Benign clients: {benign_client_list} --------')

    # 数据加载
    train_local_dls, val_local_dls, test_dl, net_dataidx_map, traindata_cls_counts, data_distributions = get_dataloader(args)

    # 统计每个客户端的“本地少数类”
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

    # 选择模型（保持和 FedKDDC 一致）
    if args.dataset == 'cifar10':
        model_fn = simplecnn
    elif args.dataset == 'cifar100':
        model_fn = simplecnn
    elif args.dataset == 'fashionMnist':
        model_fn = fashioncnn
    elif args.dataset == 'svhn':
        model_fn = simplecnn
    elif args.dataset == 'yahoo_answers':
        model_fn = textcnn
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    # 初始化全局模型和本地模型
    global_model = model_fn(cfg['classes_size'])
    global_parameters = global_model.state_dict()

    local_models = []
    best_val_acc_list, best_test_acc_list = [], []
    for i in range(cfg['client_num']):
        m = model_fn(cfg['classes_size'])
        m.load_state_dict(global_parameters)
        local_models.append(m)
        best_val_acc_list.append(0.0)
        best_test_acc_list.append(0.0)

    # 记录各轮指标
    round_mean_pre_personalized = []
    round_mean_post_personalized = []
    round_mean_pre_generalized = []
    round_mean_post_generalized = []
    round_mean_pre_local_minority = []
    round_mean_post_local_minority = []
    round_mean_best_personalized = []
    round_start_times = []
    round_end_times = []

    # =================== 全局通信轮 ===================
    for round_idx in range(cfg["comm_round"]):
        party_list_this_round = party_list_rounds[round_idx]

        round_start_time = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
        print(f"这一轮开始时间为 {round_start_time}")
        round_start_times.append(round_start_time)

        nets_this_round = {k: local_models[k] for k in party_list_this_round}

        (
            mean_pre_personalized,
            mean_post_personalized,
            mean_pre_generalized,
            mean_post_generalized,
            mean_pre_local_minority,
            mean_post_local_minority,
            mean_best_personalized,
        ) = local_train_pFedMe(
            args,
            round_idx,
            nets_this_round,
            global_model,
            train_local_dls,
            val_local_dls,
            test_dl,
            data_distributions,
            best_val_acc_list,
            best_test_acc_list,
            benign_client_list,
            client_local_minority,
        )

        round_end_time = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
        print(f"这一轮结束的时间 {round_end_time}")
        round_end_times.append(round_end_time)

        # 计算 FedAvg 权重
        total_data_points = sum([len(net_dataidx_map[k]) for k in party_list_this_round])
        fed_avg_freqs = {
            k: len(net_dataidx_map[k]) / total_data_points
            for k in party_list_this_round
        }

        # 备份上一轮全局参数（用于 pFedMe 风格的 beta 平滑）
        prev_global_state = copy.deepcopy(global_parameters)

        # 先做一次普通 FedAvg 聚合
        aggregated_global = normal_aggregation(
            cfg, nets_this_round, fed_avg_freqs, global_parameters
        )

        # 再按 pFedMe 中的 beta 做平滑： w_new = (1 - beta) * w_old + beta * w_fedavg
        beta = args.beta
        new_global_state = {}
        for k in aggregated_global.keys():
            new_global_state[k] = (
                (1.0 - beta) * prev_global_state[k]
                + beta * aggregated_global[k]
            )
        global_model.load_state_dict(new_global_state)
        global_parameters = global_model.state_dict()

        # 记录各轮指标
        round_mean_pre_personalized.append(mean_pre_personalized)
        round_mean_post_personalized.append(mean_post_personalized)
        round_mean_pre_generalized.append(mean_pre_generalized)
        round_mean_post_generalized.append(mean_post_generalized)
        round_mean_pre_local_minority.append(mean_pre_local_minority)
        round_mean_post_local_minority.append(mean_post_local_minority)
        round_mean_best_personalized.append(mean_best_personalized)

        print('>> (Current) Round {} | Local Per (Mean Best Personalized, benign): {:.5f}'.format(
            round_idx, mean_best_personalized))
        print('>> [Stats]  Round {} | '
              'Mean Personalized (pre/post): {:.5f} / {:.5f} | '
              'Mean Generalized (pre/post): {:.5f} / {:.5f} | '
              'Mean LocalMinority (pre/post): {:.5f} / {:.5f}'.format(
            round_idx,
            mean_pre_personalized, mean_post_personalized,
            mean_pre_generalized, mean_post_generalized,
            mean_pre_local_minority, mean_post_local_minority
        ))
        print('-' * 80)

    # =================== 写 txt 文件（画图用） ===================
    log_filename = f"pfedme_metrics_svhn{timestr}.txt"
    with open(log_filename, "w", encoding="utf-8") as f:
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
