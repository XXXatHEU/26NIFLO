#main training file
import copy
import math
import random
import time

import numpy as np
import torch.nn as nn
import torch
import torch.optim as optim
import sys
from config import get_args
from utils import aggregation_by_graph, update_graph_matrix_neighbor_distribution,normal_aggregation
from test import compute_acc, compute_local_test_accuracy, compute_acc_on_class_subset
from model import simplecnn, textcnn,fashioncnn
from prepare_data import get_dataloader
from attack import *
import torch.nn.functional as F

#local training of FedKDDC, including the training of the personalized models and the global models
def local_train_FedKDDC(args, round, nets_this_round,teachers_this_round, cluster_models, train_local_dls, val_local_dls, test_dl, data_distributions, best_val_acc_list, best_test_acc_list, benign_client_list,client_local_minority):
        
    print('training student')   #train personalized models
    # 新增：用于统计本轮 benign 客户端训练前/后 的平均指标
    pre_personalized_acc_list = []
    post_personalized_acc_list = []
    pre_generalized_acc_list = []
    post_generalized_acc_list = []
    pre_local_minority_list = []   # 本地验证集上的少数类准确率（pre）
    post_local_minority_list = []  # 本地验证集上的少数类准确率（post）

    for net_id, net in nets_this_round.items():   #each local training

        teacher=teachers_this_round[net_id]
        train_local_dl = train_local_dls[net_id]
        data_distribution = data_distributions[net_id]

        eps = 1e-6                                                      # *** 新增 ***
        p = data_distribution.copy()                                    # *** 新增 ***
        mask = (p > 0)                                                  # *** 新增 ***
        inv = np.zeros_like(p)                                          # *** 新增 ***
        inv[mask] = 1.0 / (p[mask] + eps)                               # *** 新增 ***
        if mask.sum() > 0:                                              # *** 新增 ***
            inv = inv / inv[mask].mean()                                # *** 新增 ***
        inv[mask] = np.clip(inv[mask], 0.5, 3.0)                        # *** 新增 ***
        cls_weights_tensor = torch.from_numpy(inv).float().cuda()      # *** 新增 ***

        if net_id in benign_client_list:   #first test

            local_val_dl = val_local_dls[net_id]
            local_minority_classes = sorted(list(client_local_minority.get(net_id, [])))

            val_acc = compute_acc(net, local_val_dl)
            personalized_test_acc, generalized_test_acc = compute_local_test_accuracy(net, test_dl, data_distribution)  
            # (3) 本地验证集上的“本地少数类准确率”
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
                    net_id, val_acc, personalized_test_acc, generalized_test_acc, local_minority_acc_pre
                )
            )
        # Set Optimizer
        if args.optimizer == 'adam':
            optimizer = optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=args.lr, weight_decay=args.reg)
        elif args.optimizer == 'amsgrad':
            optimizer = optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=args.lr, weight_decay=args.reg,
                                amsgrad=True)
        elif args.optimizer == 'sgd':
            optimizer = optim.SGD(filter(lambda p: p.requires_grad, net.parameters()), lr=args.lr, momentum=0.9, weight_decay=args.reg)
        ce_personal = torch.nn.CrossEntropyLoss(weight=cls_weights_tensor).cuda()  # *** 修改 ***
        kl=nn.KLDivLoss(reduction="batchmean").cuda()

        net.cuda()
        net.train()
        teacher.cuda()
        teacher.eval()
        
        iterator = iter(train_local_dl)
        for iteration in range(args.num_local_iterations):
            try:
                x, target = next(iterator)
            except StopIteration:
                iterator = iter(train_local_dl)  
                x, target = next(iterator)
            x, target = x.cuda(), target.cuda()
            with torch.no_grad():
                teacher_out=teacher(x)
            
            optimizer.zero_grad()
            target = target.long()

            out = net(x)

            # ===================== ★★★ 修改：warmup + 动态 alpha3 ★★★
            if round == 0:
                # 第 0 轮：只用带类别权重的 CE，不做蒸馏
                loss = ce_personal(out, target)                           # *** 修改 ***
            else:
                ce_loss = ce_personal(out, target)                        # *** 新增 ***
                T = args.T                                                # *** 新增 ***
                kd_loss = kl(                                            # *** 新增 ***
                    F.log_softmax(out / T, dim=1),
                    F.softmax(teacher_out / T, dim=1),
                ) * (T * T)

                # 你原来的写法是：
                #   max_alpha3 = args.alpha3
                #   factor = min(1.0, (round - warmup_rounds + 1) / 10.0)
                #   cur_alpha3 = max_alpha3 * factor
                # 我这边沿用同一套，但用 cur_alpha3 同时控制 CE 和 KD：
                warmup_rounds = 3                                      # *** 新增 ***
                max_alpha3 = args.alpha3                                  # *** 新增 ***
                if round < warmup_rounds:                                 # *** 新增 ***
                    cur_alpha3 = 0.0
                else:
                    factor = min(1.0, (round - warmup_rounds + 1) / 10.0) # *** 新增 ***
                    cur_alpha3 = max_alpha3 * factor                      # *** 新增 ***

                # ★★★ 这里就是你纠结的地方：用 (1 - cur_alpha3)，而不是 (1 - args.alpha3) ★★★
                loss = (1.0 - cur_alpha3) * ce_loss + cur_alpha3 * kd_loss  # *** 修改 ***

            loss.backward()
            optimizer.step()

        
        if net_id in benign_client_list:    #second test
            local_val_dl = val_local_dls[net_id]
            local_minority_classes = sorted(list(client_local_minority.get(net_id, [])))
            val_acc = compute_acc(net, local_val_dl)
            personalized_test_acc, generalized_test_acc = compute_local_test_accuracy(net, test_dl, data_distribution)
            # (3) 本地验证集上的“本地少数类准确率”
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
                    net_id, val_acc, personalized_test_acc, generalized_test_acc, local_minority_acc_post
                )
            )
        net.to('cpu')
    print('training teachers')   #train global models
    for net_id, teacher in teachers_this_round.items():
        
        train_local_dl = train_local_dls[net_id]
        data_distribution = data_distributions[net_id]

      
        # Set Optimizer
        if args.optimizer == 'adam':
            optimizer_teacher = optim.Adam(filter(lambda p: p.requires_grad, teacher.parameters()), lr=args.lr, weight_decay=args.reg)
        elif args.optimizer == 'amsgrad':
            optimizer_teacher = optim.Adam(filter(lambda p: p.requires_grad, teacher.parameters()), lr=args.lr, weight_decay=args.reg,
                                amsgrad=True)
        elif args.optimizer == 'sgd':
            optimizer_teacher = optim.SGD(filter(lambda p: p.requires_grad, teacher.parameters()), lr=args.lr, momentum=0.9, weight_decay=args.reg)
        criterion = torch.nn.CrossEntropyLoss()
       
        teacher.cuda()
        teacher.train()
        iterator = iter(train_local_dl)
        for iteration in range(args.num_local_iterations):
            try:
                x, target = next(iterator)
            except StopIteration:
                iterator = iter(train_local_dl) 
                x, target = next(iterator)
            x, target = x.cuda(), target.cuda()
            
            optimizer_teacher.zero_grad()
            target = target.long()

            out = teacher(x)
            loss = criterion(out, target)
    
                
            loss.backward()
            optimizer_teacher.step()

        teacher.to('cpu')
        teacher.to('cpu')

        # 当前这一轮、训练前 / 训练后 各客户端个性化 / 全局准确率的平均值
    if len(pre_personalized_acc_list) > 0:
        mean_pre_personalized = float(np.mean(pre_personalized_acc_list))
        mean_pre_generalized = float(np.mean(pre_generalized_acc_list))
        mean_pre_local_minority = float(np.mean(pre_local_minority_list))  # <<< NEW
    else:
        mean_pre_personalized = 0.0
        mean_pre_generalized = 0.0
        mean_pre_local_minority = 0.0  # <<< NEW

    if len(post_personalized_acc_list) > 0:
        mean_post_personalized = float(np.mean(post_personalized_acc_list))
        mean_post_generalized = float(np.mean(post_generalized_acc_list))
        mean_post_local_minority = float(np.mean(post_local_minority_list))  # <<< NEW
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


now = int(time.time())   
timeArray = time.localtime(now)
new_time=timeArray
timestr = "{}-{:02d}-{:02d}_{:02d}-{:02d}-{:02d}".format(
    timeArray[0], timeArray[1], timeArray[2],
    timeArray[3], timeArray[4], timeArray[5]
)
print(timestr)
args, cfg = get_args()
print(args)
seed = args.init_seed
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
random.seed(seed)


party_list = [i for i in range(args.n_parties)]
party_list_rounds = []

for i in range(args.comm_round):
    party_list_rounds.append(party_list)

benign_client_list = random.sample(party_list, int(args.n_parties * (1-args.attack_ratio)))  #set benign clients
benign_client_list.sort()
print(f'>> -------- Benign clients: {benign_client_list} --------')

train_local_dls, val_local_dls, test_dl, net_dataidx_map, traindata_cls_counts, data_distributions = get_dataloader(args)   #get data partition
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
#set models
if args.dataset == 'cifar10':
    model = simplecnn
elif args.dataset == 'cifar100':
    model = simplecnn
elif args.dataset == 'fashionMnist':
    model=fashioncnn  
elif args.dataset == 'svhn':
    model=simplecnn
elif args.dataset == 'yahoo_answers':
    model = textcnn       
                  
#initilization of the models    
global_model = model(cfg['classes_size'])
global_parameters = global_model.state_dict()  
global_model_teacher = model(cfg['classes_size'])
global_parameters_teacher = global_model_teacher.state_dict()  
local_models = []
local_models_teacher = []
best_val_acc_list, best_test_acc_list = [],[]
dw = []
for i in range(cfg['client_num']):    #initilization of the local models and the accuracy
    local_models.append(model(cfg['classes_size']))
    local_models_teacher.append(model(cfg['classes_size']))
    dw.append({key : torch.zeros_like(value) for key, value in local_models[i].named_parameters()})
    best_val_acc_list.append(0)
    best_test_acc_list.append(0)

graph_matrix = torch.ones(len(local_models), len(local_models)) / (len(local_models)-1)                 
graph_matrix[range(len(local_models)), range(len(local_models))] = 0   #initialze aggregation weights

for net in local_models:
    net.load_state_dict(global_parameters)


    
cluster_model_vectors = {}
# 新增：每轮指标的记录列表
round_mean_pre_personalized = []
round_mean_post_personalized = []
round_mean_pre_generalized = []
round_mean_post_generalized = []
round_mean_pre_local_minority = []   # <<< NEW
round_mean_post_local_minority = []  # <<< NEW
round_mean_best_personalized = []
round_start_times = []
round_end_times = []
for round in range(cfg["comm_round"]):
    party_list_this_round = party_list_rounds[round]  #all in
    round_start_time = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
    print(f"这一轮开始时间为{round_start_time}")
    nets_this_round = {k: local_models[k] for k in party_list_this_round}
    teachers_this_round = {k: local_models_teacher[k] for k in party_list_this_round}

    for key,teacher in teachers_this_round.items():
        teachers_this_round[key].load_state_dict(global_parameters_teacher)    #each teacher load global model
    distributions_this_round={k:data_distributions[k] for k in party_list_this_round}
    nets_param_start = {k: copy.deepcopy(local_models[k]) for k in party_list_this_round}
    teachers_param_start = {k: copy.deepcopy(local_models_teacher[k]) for k in party_list_this_round}
    (
        mean_pre_personalized,
        mean_post_personalized,
        mean_pre_generalized,
        mean_post_generalized,
        mean_pre_local_minority,  # <<< NEW
        mean_post_local_minority,  # <<< NEW
        mean_best_personalized,
    ) = local_train_FedKDDC(
        args, round, nets_this_round, teachers_this_round, cluster_model_vectors,
        train_local_dls, val_local_dls, test_dl, data_distributions,
        best_val_acc_list, best_test_acc_list, benign_client_list,client_local_minority,  # <<< NEW
    )
    round_end_time = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
    print(f"这一轮结束的时间{round_end_time}")
    round_start_times.append(round_start_time)
    round_end_times.append(round_end_time)
    total_data_points = sum([len(net_dataidx_map[k]) for k in party_list_this_round])
    fed_avg_freqs = {k: len(net_dataidx_map[k]) / total_data_points for k in party_list_this_round}   #compute normal aggregation weights

    #attack is not performed if all the clients are be benign clients
    manipulate_gradient(args, None, nets_this_round, benign_client_list, nets_param_start)  #attack student model
    manipulate_gradient(args, None, teachers_this_round, benign_client_list, teachers_param_start)  #attack teacher model

    graph_matrix = update_graph_matrix_neighbor_distribution(graph_matrix, nets_this_round, distributions_this_round, global_parameters, dw, fed_avg_freqs, args.alpha1, args.alpha2,args.T,args.difference_measure)   #compute the aggregation weights
    cluster_model_vectors = aggregation_by_graph(cfg, graph_matrix, nets_this_round, global_parameters)             #aggregate personalized models and load state dict for the local models                                 

    aggregated_teacher=normal_aggregation(cfg, teachers_this_round, fed_avg_freqs,global_parameters)   #aggregate global models and load state dict for the client global model

    global_model_teacher.load_state_dict(aggregated_teacher)
    global_parameters_teacher = global_model_teacher.state_dict()
    # 记录各轮指标
    round_mean_pre_personalized.append(mean_pre_personalized)
    round_mean_post_personalized.append(mean_post_personalized)
    round_mean_pre_generalized.append(mean_pre_generalized)
    round_mean_post_generalized.append(mean_post_generalized)
    round_mean_pre_local_minority.append(mean_pre_local_minority)
    round_mean_post_local_minority.append(mean_post_local_minority)
    round_mean_best_personalized.append(mean_best_personalized)

    print('>> (Current) Round {} | Local Per (Mean Best Personalized, benign): {:.5f}'.format(
        round, mean_best_personalized))
    print('>> [Stats]  Round {} | '
          'Mean Personalized (pre/post): {:.5f} / {:.5f} | '
          'Mean Generalized (pre/post): {:.5f} / {:.5f} | '
          'Mean LocalMinority (pre/post): {:.5f} / {:.5f}'.format(
        round,
        mean_pre_personalized, mean_post_personalized,
        mean_pre_generalized, mean_post_generalized,
        mean_pre_local_minority, mean_post_local_minority
    ))
    print('-' * 80)

# =====================================================================================
#                        训练结束：写出 txt 文件（画图用）
# =====================================================================================
log_filename = f"fedkddc_metrics_优化版_在原来基础上加了少数类权重_权重0.45_温柔_T1.0_svhn{timestr}.txt"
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




