import numpy as np
import torch
import torch.nn.functional as F
import math
import torch.optim as optim
import torch.nn as nn
import copy
from torch.optim.lr_scheduler import CosineAnnealingLR
from utils import init_model
import math
from copy import deepcopy
import warnings
import torch
from torch.nn import Module
from torch.autograd import Variable
from torch.optim.lr_scheduler import _LRScheduler
from sklearn.metrics.pairwise import cosine_similarity
import datetime
from sklearn.cluster import KMeans
##############################################################################
# General server function
##############################################################################

def receive_client_models(args, client_nodes, select_list, size_weights):
    client_params = []
    for idx in select_list:
        if ('fedlaw' in args.server_method) or ('fedawa' in args.server_method):
            client_params.append(client_nodes[idx].model.get_param(clone = True))
            
        else:
            client_params.append(copy.deepcopy(client_nodes[idx].model.state_dict()))
    
    agg_weights = [size_weights[idx] for idx in select_list]
    agg_weights = [w/sum(agg_weights) for w in agg_weights]

    return agg_weights, client_params



def receive_client_models_pool(args, client_nodes, select_list, size_weights):
    client_params = []
    for idx in select_list:
        if ('fedlaw' in args.server_method) or ('fedawa' in args.server_method):
            client_params.append(client_nodes[idx].model.get_param(clone = True))
         
        else:
            client_params.append(copy.deepcopy(client_nodes[idx].model.state_dict()))
    
    agg_weights = [size_weights[idx] for idx in select_list]

    return agg_weights, client_params

def get_model_updates(client_params, prev_para):
    prev_param = copy.deepcopy(prev_para)
    client_updates = []
    for param in client_params:
        client_updates.append(param.sub(prev_param))
    return client_updates

def get_client_params_with_serverlr(server_lr, prev_param, client_updates):
    client_params = []
    with torch.no_grad():
        for update in client_updates:
            param = prev_param.add(update*server_lr)
            client_params.append(param)
    return client_params



global_T_weights_dict={}
global_T_weights = None   # ★ 新增：全局 T（长度 = node_num），用于部分客户端参与时保持一致性


"""
    聚合逻辑
"""
def Server_update(args, central_node, client_nodes, select_list, size_weights,rounds_num=None,change=0):
    '''
    server update functions：根据 server_method 决定用哪种聚合
    '''
    global size_weights_global
    global global_T_weights

    # 第一轮把 size_weights 存成全局变量，用作初始权重
    if rounds_num==change:
        size_weights_global=size_weights


    # 1. 收集本轮被选中的客户端模型
    if args.server_method == 'fedawa':
        # FedAWA 版本，用 size_weights_global 作为初始聚合权重
        agg_weights, client_params = receive_client_models_pool(args, client_nodes, select_list, size_weights_global)
    else:
        agg_weights, client_params = receive_client_models(args, client_nodes, select_list, size_weights)
    print(agg_weights)

    # 2. 根据 server_method 不同，决定聚合方式
    if args.server_method == 'fedavg':
        avg_global_param = fedavg(client_params, agg_weights)

        central_node.model.load_state_dict(avg_global_param)

    elif args.server_method == 'fedadam':
        # # 1) 先 FedAvg 得到 w_avg
        # w_avg = fedavg(client_params, agg_weights)
        #
        # # 2) FedAdam server update
        # new_global_param = fedadam_aggregate(args, central_node, w_avg)
        #
        # # 3) load 回 server
        # central_node.model.load_state_dict(new_global_param)
        w_avg = fedavg(client_params, agg_weights)
        new_global_param = fedadam_aggregate(central_node, w_avg)
        central_node.model.load_state_dict(new_global_param, strict=False)




    elif args.server_method == 'fedawa':
        # print(rounds_num)
        # FedAWA：先用 client_params + 当前 global_T_weights 求出自适应权重
        # 再据此聚合出新的参数
        if rounds_num==change:
            global_T_weights=torch.tensor(agg_weights, dtype=torch.float32).to('cuda')


        avg_global_param,cur_global_T_weight = fedawa(args,client_params, agg_weights,central_node,rounds_num,global_T_weights)
        global_T_weights=cur_global_T_weight
        for i in range(len(select_list)):
            size_weights_global[select_list[i]] = global_T_weights[i]
        print("Global size weights:",size_weights_global)
        central_node.model.load_param(avg_global_param)




    else:
        raise ValueError('Undefined server method...')

    return central_node
# def Server_update(args, central_node, client_nodes, select_list, size_weights,
#                   rounds_num=None, change=0):
#     """
#     server update functions：根据 server_method 决定用哪种聚合
#     支持：部分客户端参与（select_ratio < 1）
#     """
#     global global_T_weights
#
#     # ---------- 1. 第一次初始化全局 T（长度 = 所有客户端数） ----------
#     # change 一般是 0，也就是在第 0 轮初始化一次
#     if (rounds_num == change) or (global_T_weights is None):
#         # 用样本占比 size_weights 作为 T 的初始值（论文也是这个思路）
#         global_T_weights = torch.tensor(
#             size_weights, dtype=torch.float32, device='cuda'
#         )
#         # 例如：tensor([0.03, 0.04, 0.02, ...])，长度 = args.node_num
#
#     # ---------- 2. 收集本轮被选中的客户端模型 ----------
#     if args.server_method == 'fedawa':
#         # FedAWA 分支：这里只是把被选中的 client 的模型取出来
#         # size_weights 仍然是原始的样本比例，用来生成 agg_weights（如果你想用的话）
#         agg_weights, client_params = receive_client_models_pool(
#             args, client_nodes, select_list, size_weights
#         )
#     else:
#         # 其它方法（fedavg）
#         agg_weights, client_params = receive_client_models(
#             args, client_nodes, select_list, size_weights
#         )
#
#     print("agg_weights:", agg_weights)
#
#     # ---------- 3. 普通 FedAvg ----------
#     if args.server_method == 'fedavg':
#         avg_global_param = fedavg(client_params, agg_weights)
#         central_node.model.load_state_dict(avg_global_param)
#         return central_node
#
#     # ---------- 4. FedAWA：只更新本轮选中客户端的 T ----------
#     if args.server_method == 'fedawa':
#         # 从“全局 T（长度 = node_num）”里面，抽出本轮选中的那一部分
#         # subset_T 的长度 = len(select_list)
#         subset_T = global_T_weights[select_list]
#
#         # 用子集 T + 本轮的 client_params 做 FedAWA 更新
#         avg_global_param, updated_subset_T = fedawa(
#             args,
#             parameters=client_params,            # 本轮选中的 local 模型
#             list_nums_local_data=agg_weights,    # 这里其实没怎么用到，也保留接口
#             central_node=central_node,
#             rounds=rounds_num,
#             global_T_weight=subset_T             # ★ 这里传的是“子集 T”
#         )
#
#         # 把更新后的子集 T 写回“全局 T 的对应位置”
#         for i, cid in enumerate(select_list):
#             global_T_weights[cid] = updated_subset_T[i]
#
#         print("Updated Global T (all clients):", global_T_weights)
#
#         # 用这轮聚合后的参数更新全局模型
#         central_node.model.load_param(avg_global_param)
#         return central_node
#
#     # ---------- 5. 其它没定义的方法 ----------
#     raise ValueError('Undefined server method...')


#fedmy sample



# FedAvg
def fedavg(parameters, list_nums_local_data):
    """
    parameters: 每个 client 的 state_dict 列表
    list_nums_local_data: 每个 client 的聚合权重（一般是样本数）
    """

    fedavg_global_params = copy.deepcopy(parameters[0])
    # d=[]
    for name_param in parameters[0]:
        list_values_param = []
        for dict_local_params, num_local_data in zip(parameters, list_nums_local_data):
            # print(dict_local_params[name_param])
            list_values_param.append(dict_local_params[name_param] * num_local_data)
        # print("list_values_param:",list_values_param)
        value_global_param = sum(list_values_param) / sum(list_nums_local_data)
        # print("value_global_param:",value_global_param)
   
        # print("name_param:"+name_param+':',fedavg_global_params[name_param]-value_global_param)


        # print("name_param:"+name_param+':',torch.mean(torch.abs(fedavg_global_params[name_param]-value_global_param)))
        # if name_param[-6:]=="weight":
        # a=1-torch.mean(torch.abs(fedavg_global_params[name_param]-value_global_param))
        # d.append(a.item())
        # d=0.999
        fedavg_global_params[name_param] = value_global_param
    # exit()
    # print(d)
    return fedavg_global_params






def unflatten_weight(M, flat_w):
 
    ws = (t.view(s) for (t, s) in zip(flat_w.split(M._weights_numels), M._weights_shapes))
    
    for (m, n), w in zip(M._weights_module_names, ws):
        # print(type(m))
        # exit()
        # print(m,n,w)
        if 'Batch' in str(type(m)):
            print(m,n,w)
        setattr(m, n, w)
    # exit()
    # yield
    # for m, n in M._weights_module_names:
    #     setattr(m, n, None)




def to_var(x, requires_grad=True):
    if isinstance(x, dict):
        return {k: to_var(v, requires_grad) for k, v in x.items()}
    elif torch.is_tensor(x):
        if torch.cuda.is_available():
            x = x.cuda()
        return Variable(x, requires_grad=requires_grad)
    else:
        return x

def _cost_matrix(x, y, dis, p=2):
        d_cosine = nn.CosineSimilarity(dim=-1, eps=1e-8)
    
        
        x_col = x.unsqueeze(-2)
        y_lin = y.unsqueeze(-3)
        if dis == 'cos':
            # print('cos_dis')
            C = 1-d_cosine(x_col, y_lin)
        elif dis == 'euc':
            # print('euc_dis')
            C= torch.mean((torch.abs(x_col - y_lin)) ** p, -1)
        return C
#fedgroupavg_para group mean
def fedawa(args,parameters, list_nums_local_data,central_node,rounds,global_T_weight):
    param=central_node.model.get_param()

    global_params = copy.deepcopy(param)
   

    
    flat_w_list = [dict_local_params['flat_w'] for dict_local_params in parameters]
    
    

    local_param_list = torch.stack(flat_w_list)
    
    T_weights = to_var(global_T_weight)
    
    
    if args.server_optimizer=='sgd':
        Attoptimizer = torch.optim.SGD([T_weights], lr=0.01, momentum=0.9, weight_decay=5e-4)
    elif args.server_optimizer=='adam':
        Attoptimizer = optim.Adam([T_weights], lr=0.001, betas=(0.5, 0.999))
    
    
    print("T_weights_before update:",torch.nn.functional.softmax(T_weights, dim=0))
   



    #num of server update
    
    for i in range(args.server_epochs):
        print("server weight update:",i)
        


        probability_train = torch.nn.functional.softmax(T_weights, dim=0)
        

        C = _cost_matrix(global_params['flat_w'].detach().unsqueeze(0), local_param_list.detach(), args.reg_distance)
     
        reg_loss = torch.sum(probability_train* C, dim=(-2, -1))
        print("reg_loss:",reg_loss)






        client_grad=local_param_list-global_params['flat_w']

    
        column_sum=torch.matmul(probability_train.unsqueeze(0),client_grad) #weighted sum
       

        # cosine sim
        # cos_sim = torch.nn.functional.cosine_similarity(client_grad.unsqueeze(0), column_sum.unsqueeze(1), dim=2)
        # print(cos_sim)
        #
        l2_distance = torch.norm(client_grad.unsqueeze(0) - column_sum.unsqueeze(1), p=2, dim=2)
        
        
        # cosine sim
        # print("Cos_sim:",cos_sim)
        # sim_loss=-(torch.sum(probability_train*cos_sim, dim=(-2, -1)))
        # 
        print("L2_distance:",l2_distance)
        sim_loss=(torch.sum(probability_train*l2_distance, dim=(-2, -1)))

        print("Sim_loss:",sim_loss)
     
        Loss=sim_loss+reg_loss
        Attoptimizer.zero_grad()
        Loss.backward()
        Attoptimizer.step()
        print("step "+str(i)+" Loss:"+str(Loss))


 
    global_T_weight=T_weights.data
    

    print("T_weights_after update:",global_T_weight)

    print("probability_train_after update:",probability_train)



    fedavg_global_params = copy.deepcopy(parameters[0])
    # d=[]

    for name_param in parameters[0]:
        list_values_param = []
        for dict_local_params, num_local_data in zip(parameters, probability_train):
            # print(dict_local_params[name_param])
            list_values_param.append(dict_local_params[name_param] * num_local_data * args.gamma)
        # print("list_values_param:",list_values_param)
        value_global_param = sum(list_values_param) / sum(probability_train)
      
        fedavg_global_params[name_param] = value_global_param
    
    return fedavg_global_params,global_T_weight



# 源代码
# def fedadam_aggregate(args, central_node, w_avg):
#     """
#     FedAdam / FedOpt: 先 FedAvg 得到 w_avg，再用 pseudo-grad g = w_t - w_avg 做 Adam 更新
#     返回：更新后的 global state_dict（同时会更新 central_node.m / central_node.v）
#     """
#     # 允许不改 args.py 也能跑
#     server_lr = getattr(args, 'server_lr', 0.01)
#     beta1 = getattr(args, 'beta1', 0.9)
#     beta2 = getattr(args, 'beta2', 0.99)
#     tau = getattr(args, 'tau', 1e-3)
#
#     # step t
#     if not hasattr(central_node, "fedadam_t"):
#         central_node.fedadam_t = 0
#     central_node.fedadam_t += 1
#     t = central_node.fedadam_t
#
#     # 确保 m/v 存在（nodes.py 正常会在 server 且 fedadam 时初始化）
#     if (not hasattr(central_node, "m")) or (not hasattr(central_node, "v")):
#         m = copy.deepcopy(central_node.model)
#         v = copy.deepcopy(central_node.model)
#         for _, p in m.named_parameters(): p.data.zero_()
#         for _, p in v.named_parameters(): p.data.zero_()
#         central_node.m = m
#         central_node.v = v
#
#     # 当前 server 参数
#     w_t = copy.deepcopy(central_node.model.state_dict())
#     m_state = central_node.m.state_dict()
#     v_state = central_node.v.state_dict()
#
#     # 只对“参数项”做 Adam，对 BN running_mean/var 等 buffer 直接跟随 w_avg
#     param_names = set([n for n, _ in central_node.model.named_parameters()])
#
#     with torch.no_grad():
#         for k in w_t.keys():
#             if k in param_names:
#                 g = w_t[k] - w_avg[k]  # pseudo-gradient
#
#                 m_state[k] = beta1 * m_state[k] + (1 - beta1) * g
#                 v_state[k] = beta2 * v_state[k] + (1 - beta2) * (g * g)
#
#                 # bias correction（更稳）
#                 m_hat = m_state[k] / (1 - beta1 ** t)
#                 v_hat = v_state[k] / (1 - beta2 ** t)
#
#                 w_t[k] = w_t[k] - server_lr * m_hat / (torch.sqrt(v_hat) + tau)
#             else:
#                 # buffers：直接用 FedAvg 的
#                 w_t[k] = w_avg[k]
#
#     # 把 m/v 写回 central_node
#     central_node.m.load_state_dict(m_state)
#     central_node.v.load_state_dict(v_state)
#
#     return w_t


def fedadam_aggregate(central_node, w_avg):
    """
    FedAdam / FedOpt（标准版，pseudo-gradient + bias correction）
    - 先 FedAvg 得到 w_avg
    - pseudo-grad: g = w_t - w_avg
    - Adam on server: w_{t+1} = w_t - eta * m_hat / (sqrt(v_hat) + tau)

    只对可学习参数做 Adam；BN running_mean/var 等 buffer 直接用 w_avg（更稳）
    """

    # ===== 固定超参：你不想加 args，就写死，所有实验保持一致即可 =====
    eta  = 0.005  # 建议先用 0.003（比 0.01 更像“baseline”，也更不容易离谱）
    beta1 = 0.9
    beta2 = 0.99
    tau  = 1e-3
    # ===========================================================

    # server step t（跨轮累积）
    if not hasattr(central_node, "fedadam_t"):
        central_node.fedadam_t = 0
    central_node.fedadam_t += 1
    t = central_node.fedadam_t

    w_t = copy.deepcopy(central_node.model.state_dict())

    # 只更新 learnable parameters（ReparamModule 通常只有 flat_w）
    param_names = set([n for n, _ in central_node.model.named_parameters()])

    # 初始化 m/v（用 state_dict 形式存，跨轮保留）
    if (not hasattr(central_node, "m_state")) or (not hasattr(central_node, "v_state")):
        central_node.m_state = {}
        central_node.v_state = {}
        for k in w_t.keys():
            if k in param_names:
                central_node.m_state[k] = torch.zeros_like(w_t[k])
                central_node.v_state[k] = torch.zeros_like(w_t[k])

    m_state = central_node.m_state
    v_state = central_node.v_state

    with torch.no_grad():
        for k in w_t.keys():
            if k in param_names:
                g = w_t[k] - w_avg[k]  # pseudo-gradient

                m_state[k] = beta1 * m_state[k] + (1 - beta1) * g
                v_state[k] = beta2 * v_state[k] + (1 - beta2) * (g * g)

                # bias correction
                m_hat = m_state[k] / (1 - beta1 ** t)
                v_hat = v_state[k] / (1 - beta2 ** t)

                w_t[k] = w_t[k] - eta * m_hat / (torch.sqrt(v_hat) + tau)
            else:
                # buffers 直接跟随 FedAvg
                w_t[k] = w_avg[k]

    central_node.m_state = m_state
    central_node.v_state = v_state

    return w_t

