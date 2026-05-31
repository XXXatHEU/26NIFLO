import torch
import numpy as np
import copy
import cvxpy as cp
    
def compute_local_test_accuracy(model, dataloader, data_distribution):  #compute accuracy, we use personalized accuracy

    model.eval()

    toatl_label_num = np.zeros(len(data_distribution))  #initilization
    correct_label_num = np.zeros(len(data_distribution))
    model.cuda()
    generalized_total, generalized_correct = 0, 0
    with torch.no_grad():
        for batch_idx, (x, target) in enumerate(dataloader):
            x, target = x.cuda(), target.to(dtype=torch.int64).cuda()
            out = model(x)
            _, pred_label = torch.max(out.data, 1)
            correct_filter = (pred_label == target.data)
            generalized_total += x.data.size()[0]
            generalized_correct += correct_filter.sum().item()
            for i, true_label in enumerate(target.data):
                toatl_label_num[true_label] += 1
                if correct_filter[i]:
                    correct_label_num[true_label] += 1
    personalized_correct = (correct_label_num * data_distribution).sum()
    personalized_total = (toatl_label_num * data_distribution).sum()
    
    model.to('cpu')
    return personalized_correct / personalized_total, generalized_correct / generalized_total


def cal_model_cosine_difference(nets_this_round, initial_global_parameters, dw, similarity_matric):  #similarity of the models
    model_similarity_matrix = torch.zeros((len(nets_this_round),len(nets_this_round)))
    index_clientid = list(nets_this_round.keys())
    for i in range(len(nets_this_round)):
        model_i = nets_this_round[index_clientid[i]].state_dict()
        for key in dw[index_clientid[i]]:
            dw[index_clientid[i]][key] =  model_i[key] - initial_global_parameters[key]
    for i in range(len(nets_this_round)):
        for j in range(i, len(nets_this_round)):
            if similarity_matric == "all":
                diff = - torch.nn.functional.cosine_similarity(weight_flatten_all(dw[index_clientid[i]]).unsqueeze(0), weight_flatten_all(dw[index_clientid[j]]).unsqueeze(0))
                if diff < - 0.9:
                    diff = - 1.0
                model_similarity_matrix[i, j] = diff
                model_similarity_matrix[j, i] = diff
            elif  similarity_matric == "fc":
                diff = - torch.nn.functional.cosine_similarity(weight_flatten(dw[index_clientid[i]]).unsqueeze(0), weight_flatten(dw[index_clientid[j]]).unsqueeze(0))
                if diff < - 0.9:
                    diff = - 1.0
                model_similarity_matrix[i, j] = diff
                model_similarity_matrix[j, i] = diff

    # print("model_similarity_matrix" ,model_similarity_matrix)
    return model_similarity_matrix

#compute the aggregation weights of this round
def update_graph_matrix_neighbor_distribution(graph_matrix, nets_this_round, distributions_this_round,initial_global_parameters, dw, fed_avg_freqs, alpha1, alpha2,temperature,similarity_matric):
    index_clientid = list(nets_this_round.keys())
    model_difference_matrix = cal_model_cosine_difference(nets_this_round, initial_global_parameters, dw, similarity_matric)
    graph_matrix = optimizing_graph_matrix_neighbor_distribution(graph_matrix, index_clientid, distributions_this_round,model_difference_matrix, alpha1, alpha2,temperature,fed_avg_freqs)
    # print(f'Graph matrix: {graph_matrix}')
    return graph_matrix

#optimize the objective to get the aggregation weights
def optimizing_graph_matrix_neighbor_distribution(graph_matrix, index_clientid, distributions_this_round, model_difference_matrix, alpha1,alpha2, temperature,fed_avg_freqs):
    n = model_difference_matrix.shape[0]
    p = np.array(list(fed_avg_freqs.values()))
    P = np.identity(n)
    P = cp.atoms.affine.wraps.psd_wrap(P)
    G = - np.identity(n)
    h = np.zeros(n)
    A = np.ones((1, n))
    b = np.ones(1)
 
    w=np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            minus=distributions_this_round[i]-distributions_this_round[j]
            w[i,j]=np.linalg.norm(minus,2)
    w=np.exp(-w/temperature)
    normalized_w=w/w.sum(1)[:,np.newaxis]
   

    for i in range(model_difference_matrix.shape[0]):
        model_difference_vector = model_difference_matrix[i]
        distribution_similarity=normalized_w[i]
        d = -model_difference_vector.numpy()
        q = - 2 *alpha1* p-2*(1-alpha1)*distribution_similarity-alpha2*d
        x = cp.Variable(n)
        prob = cp.Problem(cp.Minimize(cp.quad_form(x, P) + q.T @ x),
                  [G @ x <= h,
                   A @ x == b]
                  )
        prob.solve()

        graph_matrix[index_clientid[i], index_clientid] = torch.Tensor(x.value)
    return graph_matrix
  
def weight_flatten(model):
    params = []
    for k in model:
        if 'fc' in k:
            params.append(model[k].reshape(-1))
    params = torch.cat(params)
    return params

def weight_flatten_all(model):
    params = []
    for k in model:
        params.append(model[k].reshape(-1))
    params = torch.cat(params)
    return params

def normal_aggregation(cfg, teachers_this_round,fed_avg_freqs,global_w):  #aggregate global models
    tmp_client_state = copy.deepcopy(global_w)
   
    for key in tmp_client_state:
        tmp_client_state[key] = torch.zeros_like(tmp_client_state[key])

    
    for id in teachers_this_round.keys():
        net_para = teachers_this_round[id].state_dict()
        for key in tmp_client_state:
            tmp_client_state[key] += net_para[key] * fed_avg_freqs[id]

    for client_id in teachers_this_round.keys():
        teachers_this_round[client_id].load_state_dict(tmp_client_state)
    
    return tmp_client_state


def aggregation_by_graph(cfg, graph_matrix, nets_this_round, global_w):    #aggregate personalized models
    tmp_client_state_dict = {}
    cluster_model_vectors = {}
    for client_id in nets_this_round.keys():
        tmp_client_state_dict[client_id] = copy.deepcopy(global_w)
        cluster_model_vectors[client_id] = torch.zeros_like(weight_flatten_all(global_w))
        for key in tmp_client_state_dict[client_id]:
            tmp_client_state_dict[client_id][key] = torch.zeros_like(tmp_client_state_dict[client_id][key])

    for client_id in nets_this_round.keys():
        tmp_client_state = tmp_client_state_dict[client_id]
        cluster_model_state = cluster_model_vectors[client_id]
        aggregation_weight_vector = graph_matrix[client_id]

        # if client_id==0:
        #     print(f'Aggregation weight: {aggregation_weight_vector}. Summation: {aggregation_weight_vector.sum()}')
        
        for neighbor_id in nets_this_round.keys():
            net_para = nets_this_round[neighbor_id].state_dict()
            for key in tmp_client_state:
                tmp_client_state[key] += net_para[key] * aggregation_weight_vector[neighbor_id]

        for neighbor_id in nets_this_round.keys():
            net_para = weight_flatten_all(nets_this_round[neighbor_id].state_dict())
            cluster_model_state += net_para * (aggregation_weight_vector[neighbor_id] / torch.linalg.norm(net_para))
               
    for client_id in nets_this_round.keys():
        nets_this_round[client_id].load_state_dict(tmp_client_state_dict[client_id])
    
    return cluster_model_vectors

def compute_acc(net, test_data_loader):   #accuracy
    net.eval()
    correct, total = 0, 0
    net.cuda()
    with torch.no_grad():
        for batch_idx, (x, target) in enumerate(test_data_loader):
            x, target = x.cuda(), target.to(dtype=torch.int64).cuda()
            out = net(x)
            _, pred_label = torch.max(out.data, 1)
            total += x.data.size()[0]
            correct += (pred_label == target.data).sum().item()
    net.to('cpu')
    return correct / float(total)

def compute_loss(net, test_data_loader): #loss
    net.eval()
    loss, total = 0, 0
    net.cuda()
    with torch.no_grad():
        for batch_idx, (x, target) in enumerate(test_data_loader):
            x, target = x.cuda(), target.to(dtype=torch.int64).cuda()
            out = net(x)
            loss += torch.nn.functional.cross_entropy(out, target).item()
            total += x.data.size()[0]
    net.to('cpu')
    return loss / float(total)

#pfedgraph需要的额外两个函数

def update_graph_matrix_neighbor(
    graph_matrix,
    nets_this_round,
    initial_global_parameters,
    dw,
    fed_avg_freqs,
    lambda_1,
    similarity_matric,
):
    """
    pFedGraph 用的图更新函数（不考虑 data distribution，只用模型差异 + FedAvg 频率）
    - graph_matrix: 当前的协作图矩阵 [n_clients, n_clients]
    - nets_this_round: 本轮参与的客户端模型 dict {cid: net}
    - initial_global_parameters: 初始全局模型的 state_dict
    - dw: 每个客户端相对全局模型的参数差 dict {cid: {key: tensor}}
    - fed_avg_freqs: FedAvg 权重 dict {cid: freq}
    - lambda_1: 图正则超参数（主脚本里用 args.alpha 传进来）
    - similarity_matric: "all" 或 "fc"，决定用哪些参数算余弦相似度
    """
    # 本轮参与的客户端顺序
    index_clientid = list(nets_this_round.keys())

    # 1. 先根据当前模型 & 全局模型，计算客户端间的“差异矩阵”
    model_difference_matrix = cal_model_cosine_difference(
        nets_this_round,
        initial_global_parameters,
        dw,
        similarity_matric
    )

    # 2. 再做凸优化，更新 graph_matrix 每一行的邻居权重
    graph_matrix = optimizing_graph_matrix_neighbor(
        graph_matrix,
        index_clientid,
        model_difference_matrix,
        lambda_1,
        fed_avg_freqs
    )

    return graph_matrix


def optimizing_graph_matrix_neighbor(
    graph_matrix,
    index_clientid,
    model_difference_matrix,
    lamba,
    fed_avg_freqs,
):
    """
    给定模型差异矩阵 + FedAvg 频率，求每个客户端的最优邻接权重向量。

    对每个 i 解一个二次规划：
        min_x  1/2 x^T (2λI) x + (d - 2λp)^T x
        s.t.   x >= 0,  sum(x) = 1

    其中：
      - d 是第 i 行的 model_difference_vector（模型差异）
      - p 是按 index_clientid 顺序排好的 fed_avg_freqs
    """
    n = model_difference_matrix.shape[0]

    # 按 index_clientid 的顺序取 FedAvg 频率，保证顺序和矩阵一致
    p = np.array([fed_avg_freqs[cid] for cid in index_clientid], dtype=float)

    # 二次项系数矩阵（psd）
    P = lamba * np.identity(n)
    P = cp.atoms.affine.wraps.psd_wrap(P)

    # 约束：x >= 0
    G = -np.identity(n)
    h = np.zeros(n)

    # 约束：sum(x) = 1
    A = np.ones((1, n))
    b = np.ones(1)

    for i in range(model_difference_matrix.shape[0]):
        model_difference_vector = model_difference_matrix[i]  # torch.Tensor
        d = model_difference_vector.numpy()

        # 线性项：q = d - 2λp
        q = d - 2 * lamba * p

        x = cp.Variable(n)
        prob = cp.Problem(
            cp.Minimize(cp.quad_form(x, P) + q.T @ x),
            [G @ x <= h, A @ x == b]
        )
        prob.solve()

        # 把解写回对应客户端这行（只在 index_clientid 这些列上更新）
        graph_matrix[index_clientid[i], index_clientid] = torch.Tensor(x.value)

    return graph_matrix


