# ---------------------------  FedAvg 主训练脚本：只做标准 FedAvg，不做图聚合 / 教师模型  ---------------------------

import copy
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import sys

from config import get_args
from utils import normal_aggregation  # 标准 FedAvg 聚合
from test import compute_acc, compute_local_test_accuracy, compute_acc_on_class_subset
from model import simplecnn, textcnn, fashioncnn
from prepare_data import get_dataloader
from attack import *  # 若 attack_ratio=0，这里不会真正攻击


# ======================================================================
# 本地训练（FedAvg 版本）：只有一个本地模型，没有 teacher / 图聚合
# 测试结果：
#   - 每个客户端：训练前 / 训练后 Personalized、Generalized
#   - 每一轮：benign 客户端上的四个平均值
#   - 外面再记录每一轮聚合后 global_model 的 Global Test Acc
# ======================================================================
def local_train_fedavg(
        args,
        round,
        nets_this_round,
        train_local_dls,
        val_local_dls,
        test_dl,
        data_distributions,
        best_val_acc_list,
        best_test_acc_list,
        benign_client_list,
        client_local_minority
):
    """
    对每个客户端：
      - 训练前：在验证集上算 val_acc，并在全局测试集上算 Personalized / Generalized
                用 val_acc 来更新该客户端历史最佳个性化准确率（和 FedKDDC 一致）
      - 本地训练：仅 CE loss（标准 FedAvg）
      - 训练后：重复上面的验证 + 测试逻辑

    返回：
      - mean_pre_personalized：本轮 benign 客户端 训练前 Personalized 平均
      - mean_post_personalized：本轮 benign 客户端 训练后 Personalized 平均
      - mean_pre_generalized：本轮 benign 客户端 训练前 Generalized 平均
      - mean_post_generalized：本轮 benign 客户端 训练后 Generalized 平均
    """

    print("training student (FedAvg)")

    pre_personalized_acc_list = []
    post_personalized_acc_list = []
    pre_generalized_acc_list = []
    post_generalized_acc_list = []
    pre_local_minority_acc_list = []   # <<< NEW
    post_local_minority_acc_list = []  # <<< NEW
    for net_id, net in nets_this_round.items():

        train_local_dl = train_local_dls[net_id]
        data_distribution = data_distributions[net_id]

        # ========================== 训练前评估 ==========================
        if net_id in benign_client_list:
            local_val_dl=val_local_dls[net_id]
            local_minority_list = sorted(list(client_local_minority.get(net_id, [])))  # <<< NEW
            # 1) 验证集上算 val_acc
            val_acc = compute_acc(net, local_val_dl)

            # 2) 全局测试集上算 Personalized / Generalized
            personalized_test_acc_pre, generalized_test_acc_pre = compute_local_test_accuracy(
                net, test_dl, data_distribution
            )
            # 3) 本地验证集上的少数类准确率
            local_minority_acc_pre = compute_acc_on_class_subset(
                net, test_dl, local_minority_list
            )  # <<< NEW

            # 3) 用验证集表现更新“历史最佳个性化准确率”（和 FedKDDC 完全一致）
            if val_acc > best_val_acc_list[net_id]:
                best_val_acc_list[net_id] = val_acc
                best_test_acc_list[net_id] = personalized_test_acc_pre

            pre_personalized_acc_list.append(personalized_test_acc_pre)
            pre_generalized_acc_list.append(generalized_test_acc_pre)
            pre_local_minority_acc_list.append(local_minority_acc_pre)  # <<< NEW

            print(
                ">> Client {} test1 | (Pre) Personalized: {:.5f} | Generalized: {:.5f} | LocalMinority(Val): {:.5f}".format(
                    net_id, personalized_test_acc_pre, generalized_test_acc_pre, local_minority_acc_pre
                )
            )

        # ========================== 本地训练 ==========================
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
            raise ValueError(f"Unknown optimizer: {args.optimizer}")

        criterion = nn.CrossEntropyLoss()

        net.cuda()
        net.train()

        iterator = iter(train_local_dl)
        for it in range(args.num_local_iterations):
            try:
                x, target = next(iterator)
            except StopIteration:
                iterator = iter(train_local_dl)
                x, target = next(iterator)

            x, target = x.cuda(), target.cuda()
            target = target.long()

            optimizer.zero_grad()
            out = net(x)
            loss = criterion(out, target)
            loss.backward()
            optimizer.step()

        # ========================== 训练后再测一次 ==========================
        if net_id in benign_client_list:
            local_val_dl = val_local_dls[net_id]
            local_minority_list = sorted(list(client_local_minority.get(net_id, [])))  # <<< NEW

            # 1) 验证集上算 val_acc
            val_acc = compute_acc(net, local_val_dl)

            # 2) 全局测试集上算 Personalized / Generalized
            personalized_test_acc_post, generalized_test_acc_post = compute_local_test_accuracy(
                net, test_dl, data_distribution
            )
            # 3) 本地验证集上的少数类准确率
            local_minority_acc_post = compute_acc_on_class_subset(
                net, test_dl, local_minority_list
            )  # <<< NEW

            # 3) 同样用验证集表现更新历史最佳（判断条件和训练前完全一致）
            if val_acc > best_val_acc_list[net_id]:
                best_val_acc_list[net_id] = val_acc
                best_test_acc_list[net_id] = personalized_test_acc_post

            post_personalized_acc_list.append(personalized_test_acc_post)
            post_generalized_acc_list.append(generalized_test_acc_post)
            post_local_minority_acc_list.append(local_minority_acc_post)  # <<< NEW

            print(
                ">> Client {} test2 | (Post) Personalized: {:.5f} | Generalized: {:.5f} | LocalMinority(Val): {:.5f}".format(
                    net_id, personalized_test_acc_post, generalized_test_acc_post, local_minority_acc_post
                )
            )

        net.to("cpu")

    # 当前这一轮、训练前 / 训练后 各客户端个性化 / 全局准确率的平均值
    if len(pre_personalized_acc_list) > 0:
        mean_pre_personalized = float(np.mean(pre_personalized_acc_list))
        mean_pre_generalized = float(np.mean(pre_generalized_acc_list))
        mean_pre_local_minority = float(np.mean(pre_local_minority_acc_list))   # <<< NEW
    else:
        mean_pre_personalized = 0.0
        mean_pre_generalized = 0.0
        mean_pre_local_minority = 0.0   # <<< NEW

    if len(post_personalized_acc_list) > 0:
        mean_post_personalized = float(np.mean(post_personalized_acc_list))
        mean_post_generalized = float(np.mean(post_generalized_acc_list))
        mean_post_local_minority = float(np.mean(post_local_minority_acc_list))  # <<< NEW
    else:
        mean_post_personalized = 0.0
        mean_post_generalized = 0.0
        mean_post_local_minority = 0.0  # <<< NEW
        # ========== 在函数内部计算“当前轮结束后的 历史最佳个性化均值” ==========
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
        mean_pre_local_minority,  # <<< NEW
        mean_post_local_minority,  # <<< NEW
        mean_best_personalized,
    )



# ======================================================================
#                           主训练流程（FedAvg）
# ======================================================================

now = int(time.time())
timeArray = time.localtime(now)
timestr = "{}-{:02d}-{:02d}_{:02d}-{:02d}-{:02d}".format(
    timeArray[0], timeArray[1], timeArray[2],
    timeArray[3], timeArray[4], timeArray[5]
)
print(timestr)

# ------- 加载命令行参数 -------
args, cfg = get_args()
print(args)

# ------- 随机种子 -------
seed = args.init_seed
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
random.seed(seed)

# ------- 客户端列表 -------
party_list = [i for i in range(args.n_parties)]
party_list_rounds = []
for i in range(args.comm_round):
    party_list_rounds.append(party_list)

# ------- 选择良性客户端（attack_ratio=0 时就是全部） -------
benign_client_list = random.sample(
    party_list, int(args.n_parties * (1 - args.attack_ratio))
)
benign_client_list.sort()
print(f">> -------- Benign clients: {benign_client_list} --------")

# ------- 加载数据 -------
(
    train_local_dls,
    val_local_dls,
    test_dl,
    net_dataidx_map,
    traindata_cls_counts,
    data_distributions,
) = get_dataloader(args)
# ------- 统计每个客户端的“本地少数类”（和 train_rekd 一样） -------  <<< NEW
num_classes = cfg["classes_size"]
client_local_minority = {}

# 这里 traindata_cls_counts 是 (num_clients, num_classes) 的矩阵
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
# ------- 选择模型结构 -------
if args.dataset == "cifar10":
    model = simplecnn
elif args.dataset == "cifar100":
    model = simplecnn
elif args.dataset == "fashionMnist":
    model = fashioncnn
elif args.dataset == "svhn":
    model = simplecnn
elif args.dataset == "yahoo_answers":
    model = textcnn
else:
    raise ValueError(f"Unknown dataset: {args.dataset}")

# ------- 初始化全局模型 -------
global_model = model(cfg["classes_size"])
global_parameters = global_model.state_dict()

# ------- 初始化本地模型 & 最优验证集 / 个性化记录 -------
local_models = []
best_val_acc_list, best_test_acc_list = [], []

for i in range(cfg["client_num"]):
    net = model(cfg["classes_size"])
    net.load_state_dict(global_parameters)
    local_models.append(net)
    best_val_acc_list.append(0.0)
    best_test_acc_list.append(0.0)

# ------- 为每一轮的指标准备存储列表（方便写入 txt 作图） -------
round_mean_pre_personalized = []
round_mean_post_personalized = []
round_mean_pre_generalized = []
round_mean_post_generalized = []
round_mean_pre_local_minority = []   # <<< NEW
round_mean_post_local_minority = []  # <<< NEW
round_global_test_acc = []
round_mean_best_personalized = []   # 每一轮 benign 客户端历史最佳个性化准确率均值

# ======================================================================
#                                 训练轮次
# ======================================================================
for round in range(cfg["comm_round"]):

    # 每轮开始前，把所有本地模型参数都同步为最新全局参数
    for cid in party_list_rounds[round]:
        local_models[cid].load_state_dict(global_parameters)

    party_list_this_round = party_list_rounds[round]
    nets_this_round = {k: local_models[k] for k in party_list_this_round}
    distributions_this_round = {
        k: data_distributions[k] for k in party_list_this_round
    }

    # 记录本地训练前的模型（如果你要做攻击的话）
    nets_param_start = {k: copy.deepcopy(local_models[k]) for k in party_list_this_round}

    # ---------------- 本地训练（FedAvg） ----------------
    (
        mean_pre_personalized,
        mean_post_personalized,
        mean_pre_generalized,
        mean_post_generalized,
        mean_pre_local_minority,  # <<< NEW
        mean_post_local_minority,  # <<< NEW
        mean_best_personalized,
    ) = local_train_fedavg(
        args,
        round,
        nets_this_round,
        train_local_dls,
        val_local_dls,
        test_dl,
        data_distributions,
        best_val_acc_list,
        best_test_acc_list,
        benign_client_list,
        client_local_minority,  # <<< NEW
    )

    # ---------------- 计算 FedAvg 权重（按样本数） ----------------
    total_data_points = sum(len(net_dataidx_map[k]) for k in party_list_this_round)
    fed_avg_freqs = {
        k: len(net_dataidx_map[k]) / total_data_points for k in party_list_this_round
    }

    # ---------------- 可选：恶意攻击（attack_ratio=0 时不会有影响） ----------------
    manipulate_gradient(
        args, None, nets_this_round, benign_client_list, nets_param_start
    )

    # ---------------- FedAvg 聚合 ----------------
    aggregated_global = normal_aggregation(
        cfg, nets_this_round, fed_avg_freqs, global_parameters
    )

    global_model.load_state_dict(aggregated_global)
    global_parameters = global_model.state_dict()

    # ---------------- 用“全局模型”在全局测试集上评估 ----------------
    global_test_acc = compute_acc(global_model, test_dl)

    # 记录当前轮的统计量（后面写文件用）
    round_global_test_acc.append(global_test_acc)
    round_mean_pre_personalized.append(mean_pre_personalized)
    round_mean_post_personalized.append(mean_post_personalized)
    round_mean_pre_generalized.append(mean_pre_generalized)
    round_mean_post_generalized.append(mean_post_generalized)
    round_mean_pre_local_minority.append(mean_pre_local_minority)    # <<< NEW
    round_mean_post_local_minority.append(mean_post_local_minority)  # <<< NEW
    round_mean_best_personalized.append(mean_best_personalized)

    print(
        ">> [Global]   Round {} | Global Test Acc: {:.5f}".format(
            round, global_test_acc
        )
    )
    print(
        ">> [Stats]    Round {} | "
        "Mean Personalized pre/post: {:.5f} / {:.5f} | "
        "Mean Generalized pre/post: {:.5f} / {:.5f} | "
        "Mean LocalMinority pre/post: {:.5f} / {:.5f}".format(
            round,
            mean_pre_personalized,
            mean_post_personalized,
            mean_pre_generalized,
            mean_post_generalized,
            mean_pre_local_minority,
            mean_post_local_minority,
        )
    )
    print(
        ">> [Best-So-Far] Round {} | Mean Best Personalized Acc (benign): {:.5f}".format(
            round, mean_best_personalized
        )
    )
    print("-" * 80)
# ======================================================================
#                         训练结束：写出 txt 文件
# ======================================================================

log_filename = f"fedavg_metrics_{timestr}.txt"
with open(log_filename, "w") as f:
    # 表头：方便后续用 pandas / Excel 直接读取
    f.write(
        "round,"
        "mean_pre_personalized,"
        "mean_post_personalized,"
        "mean_pre_generalized,"
        "mean_post_generalized,"
        "mean_pre_local_minority,"
        "mean_post_local_minority,"
        "mean_best_personalized,"
        "global_test_acc\n"
    )

    for r in range(cfg["comm_round"]):
        f.write(
            "{},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f}\n".format(
                r,
                round_mean_pre_personalized[r],
                round_mean_post_personalized[r],
                round_mean_pre_generalized[r],
                round_mean_post_generalized[r],
                round_mean_pre_local_minority[r],
                round_mean_post_local_minority[r],
                round_mean_best_personalized[r],
                round_global_test_acc[r],
            )
        )

print(f">> Training finished. Metrics saved to {log_filename}")
