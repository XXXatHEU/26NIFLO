# -*- coding: utf-8 -*-
"""
pFedGraph 主训练脚本（approx 版）+ 详细测试与日志：
- 单模型（无 teacher / KD）
- 本地损失：CE + λ * 图正则（cluster_model_vectors，与 approx 版相同思想）
- 每轮记录：
    * pre/post personalized / generalized / local-minority（benign client）
    * mean_best_personalized（benign client 历史最好）
    * round_start_time / round_end_time
- 训练结束写 txt 日志（画图用）
"""

import copy
import random
import time
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from config import get_args
from utils import aggregation_by_graph, update_graph_matrix_neighbor
from test import (
    compute_acc,
    compute_local_test_accuracy,
    compute_acc_on_class_subset,
)
from model import simplecnn, textcnn, fashioncnn
from prepare_data import get_dataloader
from attack import *


# ============================================================== #
# 本地训练：pFedGraph-approx + 你的测试逻辑                      #
# ============================================================== #

def local_train_pfedgraph_approx(
    args,
    round,
    nets_this_round,
    cluster_model_vectors,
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
    pFedGraph-approx 本地训练 + 你的 pre/post 测试逻辑：
    - loss = CE + lam * graph-regularization
      （这里图正则使用 cosine_similarity(cluster_vec, flat_params)）
    - 针对 benign clients：
        * 训练前：val_acc, personalized, generalized, local minority
        * 训练后：同上
        * 更新 best_val_acc_list / best_test_acc_list
    - 返回“本轮的均值指标”
    """

    print("training local models (pFedGraph-approx)")

    # 统计本轮 benign 客户端训练前/后 的平均指标
    pre_personalized_acc_list = []
    post_personalized_acc_list = []
    pre_generalized_acc_list = []
    post_generalized_acc_list = []
    pre_local_minority_list = []   # 本地少数类准确率（pre）
    post_local_minority_list = []  # 本地少数类准确率（post）

    for net_id, net in nets_this_round.items():

        train_local_dl = train_local_dls[net_id]
        data_distribution = data_distributions[net_id]

        # =============== 1. 训练前测试（只对 benign client） =============== #
        if net_id in benign_client_list:
            local_val_dl = val_local_dls[net_id]
            local_minority_classes = sorted(
                list(client_local_minority.get(net_id, []))
            )

            val_acc = compute_acc(net, local_val_dl)
            personalized_test_acc, generalized_test_acc = compute_local_test_accuracy(
                net, test_dl, data_distribution
            )
            local_minority_acc_pre = compute_acc_on_class_subset(
                net, test_dl, local_minority_classes
            )

            # 更新 best_xxx
            if val_acc > best_val_acc_list[net_id]:
                best_val_acc_list[net_id] = val_acc
                best_test_acc_list[net_id] = personalized_test_acc

            pre_personalized_acc_list.append(personalized_test_acc)
            pre_generalized_acc_list.append(generalized_test_acc)
            pre_local_minority_list.append(local_minority_acc_pre)

            print(
                ">> Client {} test1 | (Pre) Val Acc: {:.5f} | "
                "Personalized(全局): {:.5f} | Global Test Acc: {:.5f} | "
                "Local Minority Acc(Test): {:.5f}".format(
                    net_id,
                    val_acc,
                    personalized_test_acc,
                    generalized_test_acc,
                    local_minority_acc_pre,
                )
            )

        # =============== 2. 本地训练（pFedGraph-approx 风格） =============== #

        # 优化器
        if args.optimizer == "adam":
            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, net.parameters()),
                lr=args.lr,
                weight_decay=args.reg,
            )
        elif args.optimizer == "amsgrad":
            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, net.parameters()),
                lr=args.lr,
                weight_decay=args.reg,
                amsgrad=True,
            )
        elif args.optimizer == "sgd":
            optimizer = optim.SGD(
                filter(lambda p: p.requires_grad, net.parameters()),
                lr=args.lr,
                momentum=0.9,
                weight_decay=args.reg,
            )
        else:
            raise ValueError("Unknown optimizer: {}".format(args.optimizer))

        ce_loss_fn = torch.nn.CrossEntropyLoss().cuda()

        net.cuda()
        net.train()

        iterator = iter(train_local_dl)
        for iteration in range(args.num_local_iterations):
            try:
                x, target = next(iterator)
            except StopIteration:
                iterator = iter(train_local_dl)
                x, target = next(iterator)

            x, target = x.cuda(), target.cuda()
            target = target.long()

            optimizer.zero_grad()
            out = net(x)
            loss = ce_loss_fn(out, target)

            # --- pFedGraph-approx 的图正则（cosine_similarity 版） ---
            # round > 0 且本客户端已有对应的 cluster_model_vector 时进行图正则
            if round > 0 and net_id in cluster_model_vectors:
                # 聚合得到的“合作向量” [D]
                cluster_vec = cluster_model_vectors[net_id].cuda()

                # 当前模型展平
                flat_params = []
                for param in net.parameters():
                    flat_params.append(param.reshape(-1))
                flat_params = torch.cat(flat_params)  # [D]

                # 使用 cosine_similarity(cluster_vec, flat_params)
                cos_sim = F.cosine_similarity(
                    cluster_vec.unsqueeze(0),
                    flat_params.unsqueeze(0),
                )
                reg = args.lam * cos_sim

                loss = loss + reg

            loss.backward()
            optimizer.step()

        net.to("cpu")

        # =============== 3. 训练后测试（只对 benign client） =============== #
        if net_id in benign_client_list:
            local_val_dl = val_local_dls[net_id]
            local_minority_classes = sorted(
                list(client_local_minority.get(net_id, []))
            )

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
                ">> Client {} test2 | (Post) Val Acc: {:.5f} | "
                "Personalized(全局): {:.5f} | Global Test Acc: {:.5f} | "
                "Local Minority Acc(Test): {:.5f}".format(
                    net_id,
                    val_acc,
                    personalized_test_acc,
                    generalized_test_acc,
                    local_minority_acc_post,
                )
            )

    # =============== 4. 汇总本轮的均值指标 =============== #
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

    # 历史最佳个性化均值（仅 benign 客户端）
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


# ============================================================== #
#                      主程序：pFedGraph-approx                   #
# ============================================================== #

if __name__ == "__main__":

    now = int(time.time())
    timeArray = time.localtime(now)
    timestr = "{}-{:02d}-{:02d}_{:02d}-{:02d}-{:02d}".format(
        timeArray[0],
        timeArray[1],
        timeArray[2],
        timeArray[3],
        timeArray[4],
        timeArray[5],
    )
    print(timestr)

    args, cfg = get_args()
    # 所需要的额外参数写死（与 cosine 版保持一致）
    args.alpha = 0.8   # 图优化里的 λ
    args.lam = 0.01    # 本地 loss 中图正则系数
    print(args)

    seed = args.init_seed
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    random.seed(seed)

    # ---------------------------------------------------------- #
    # 客户端列表与每轮参与客户端（此处所有客户端都参与）          #
    # ---------------------------------------------------------- #
    party_list = [i for i in range(args.n_parties)]
    party_list_rounds = []
    for i in range(args.comm_round):
        party_list_rounds.append(party_list)

    # benign 客户端（可能用于攻击实验）
    benign_client_list = random.sample(
        party_list, int(args.n_parties * (1 - args.attack_ratio))
    )
    benign_client_list.sort()
    print(f">> -------- Benign clients: {benign_client_list} --------")

    # ---------------------------------------------------------- #
    # 数据加载 & 本地少数类统计                                   #
    # ---------------------------------------------------------- #
    (
        train_local_dls,
        val_local_dls,
        test_dl,
        net_dataidx_map,
        traindata_cls_counts,
        data_distributions,
    ) = get_dataloader(args)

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

    # ---------------------------------------------------------- #
    # 模型选择                                                   #
    # ---------------------------------------------------------- #
    if args.dataset == "cifar10":
        model_fn = simplecnn
    elif args.dataset == "cifar100":
        model_fn = simplecnn
    elif args.dataset == "fashionMnist":
        model_fn = fashioncnn
    elif args.dataset == "svhn":
        model_fn = simplecnn
    elif args.dataset == "yahoo_answers":
        model_fn = textcnn
    else:
        raise ValueError("Unknown dataset: {}".format(args.dataset))

    # ---------------------------------------------------------- #
    # 初始化模型与图                                             #
    # ---------------------------------------------------------- #
    global_model = model_fn(cfg["classes_size"])
    global_parameters = global_model.state_dict()

    local_models = []
    best_val_acc_list, best_test_acc_list = [], []
    dw = []

    for i in range(cfg["client_num"]):  # 循环每个客户端
        m = model_fn(cfg["classes_size"])  # 模型输出维度 = 类别数
        m.load_state_dict(global_parameters)
        local_models.append(m)
        dw.append(
            {key: torch.zeros_like(value)
             for key, value in m.named_parameters()}
        )
        best_val_acc_list.append(0.0)
        best_test_acc_list.append(0.0)

    # 初始协作图：完全图，除对角为 0
    graph_matrix = torch.ones(len(local_models), len(local_models)) / (
        len(local_models) - 1
    )
    graph_matrix[range(len(local_models)), range(len(local_models))] = 0

    # 聚合后的向量（pFedGraph-approx 使用同一套 cluster 向量）
    cluster_model_vectors = {}

    # ---------------------------------------------------------- #
    # 记录每轮指标                                               #
    # ---------------------------------------------------------- #
    round_mean_pre_personalized = []
    round_mean_post_personalized = []
    round_mean_pre_generalized = []
    round_mean_post_generalized = []
    round_mean_pre_local_minority = []
    round_mean_post_local_minority = []
    round_mean_best_personalized = []
    round_start_times = []
    round_end_times = []

    # ========================================================== #
    #                     联邦轮循环                             #
    # ========================================================== #
    for round in range(cfg["comm_round"]):
        party_list_this_round = party_list_rounds[round]  # all in
        round_start_time = time.strftime(
            "%Y-%m-%d_%H-%M-%S", time.localtime()
        )
        print(f"这一轮开始时间为 {round_start_time}")
        round_start_times.append(round_start_time)

        nets_this_round = {k: local_models[k] for k in party_list_this_round}

        nets_param_start = {
            k: copy.deepcopy(local_models[k])
            for k in party_list_this_round
        }

        (
            mean_pre_personalized,
            mean_post_personalized,
            mean_pre_generalized,
            mean_post_generalized,
            mean_pre_local_minority,
            mean_post_local_minority,
            mean_best_personalized,
        ) = local_train_pfedgraph_approx(
            args,
            round,
            nets_this_round,
            cluster_model_vectors,
            train_local_dls,
            val_local_dls,
            test_dl,
            data_distributions,
            best_val_acc_list,
            best_test_acc_list,
            benign_client_list,
            client_local_minority,
        )

        round_end_time = time.strftime(
            "%Y-%m-%d_%H-%M-%S", time.localtime()
        )
        print(f"这一轮结束的时间 {round_end_time}")
        round_end_times.append(round_end_time)

        # ------------------------------------------------------ #
        # 计算 FedAvg 权重（仅用于图优化中的正则）                #
        # ------------------------------------------------------ #
        total_data_points = sum(
            [len(net_dataidx_map[k]) for k in party_list_this_round]
        )
        fed_avg_freqs = {
            k: len(net_dataidx_map[k]) / total_data_points
            for k in party_list_this_round
        }

        # ------------------------------------------------------ #
        # 如有攻击：操作梯度（不攻击则 manipulate_gradient 空操作）#
        # ------------------------------------------------------ #
        manipulate_gradient(
            args, None, nets_this_round, benign_client_list, nets_param_start
        )

        # ------------------------------------------------------ #
        # 更新协作图 & 图聚合（pFedGraph 核心）                   #
        # ------------------------------------------------------ #
        graph_matrix = update_graph_matrix_neighbor(
            graph_matrix,
            nets_this_round,
            global_parameters,  # 初始全局参数
            dw,
            fed_avg_freqs,
            args.alpha,
            args.difference_measure,
        )
        cluster_model_vectors = aggregation_by_graph(
            cfg, graph_matrix, nets_this_round, global_parameters
        )

        # ------------------------------------------------------ #
        # 记录各轮统计指标                                       #
        # ------------------------------------------------------ #
        round_mean_pre_personalized.append(mean_pre_personalized)
        round_mean_post_personalized.append(mean_post_personalized)
        round_mean_pre_generalized.append(mean_pre_generalized)
        round_mean_post_generalized.append(mean_post_generalized)
        round_mean_pre_local_minority.append(mean_pre_local_minority)
        round_mean_post_local_minority.append(mean_post_local_minority)
        round_mean_best_personalized.append(mean_best_personalized)

        print(
            ">> (Current) Round {} | Local Per (Mean Best Personalized, benign): {:.5f}".format(
                round, mean_best_personalized
            )
        )
        print(
            ">> [Stats]  Round {} | "
            "Mean Personalized (pre/post): {:.5f} / {:.5f} | "
            "Mean Generalized (pre/post): {:.5f} / {:.5f} | "
            "Mean LocalMinority (pre/post): {:.5f} / {:.5f}".format(
                round,
                mean_pre_personalized,
                mean_post_personalized,
                mean_pre_generalized,
                mean_post_generalized,
                mean_pre_local_minority,
                mean_post_local_minority,
            )
        )
        print("-" * 80)

    # ========================================================== #
    #                     训练结束：写 txt 日志                  #
    # ========================================================== #
    log_filename = f"pfedgraph_approx_metrics_带详细测试_{timestr}.txt"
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
