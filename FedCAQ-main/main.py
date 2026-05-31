from datasets import Data
from nodes import Node
from args import args_parser
from utils import *
from server_funct import *
from client_funct import *
import os
import datetime
args = args_parser()
os.environ['CUDA_VISIBLE_DEVICES'] = args.device
import time
from collections import Counter

if __name__ == '__main__':

    # 1. 固定随机种子，保证可复现
    setup_seed(args.random_seed)
    print(args)

    # 2. 加载数据 & 划分成各个客户端的数据
    data = Data(args)

  
    # 3. 根据各客户端样本数，算 FedAvg 的“样本数权重” 第一次初始的时候用的样本数量当权重
    sample_size = []
    for i in range(args.node_num): 
        sample_size.append(len(data.train_loader[i]))
    size_weights = [i/sum(sample_size) for i in sample_size]
    
    # 4. 初始化中心节点（server），num_id = -1 代表 server
    central_node = Node(-1, data.test_loader[0], data.test_set, args)
 
    # 5. 初始化各个客户端节点
    client_nodes = {}
    for i in range(args.node_num): 
        client_nodes[i] = Node(i, data.train_loader[i], data.train_set, args) 

    # 这两个用来记录每一轮 test 精度
    final_test_acc_recorder = RunningAverage()
    test_acc_recorder = []
    avgtime=[]

    # 打开一个文件记录每轮全局准确率、best_acc 和聚合时间
    now_str = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_filename = (
        f"fedadam非异构{args.dataset}_{args.local_model}_alpha{args.dirichlet_alpha}"
        f"_N{args.node_num}_T{args.T}_E{args.E}_R{args.select_ratio}_{now_str}.txt"
    )

    # 打开文件
    acc_log_file = open(log_filename, "w", encoding="utf-8")
    acc_log_file.write("round,global_test_acc,best_acc,round_time\n")
    acc_log_file.flush()

    # 6. 联邦迭代，共 args.T 轮
    for rounds in range(args.T):
  
        print('===============Stage 1 The {:d}-th round==============='.format(rounds + 1))

        # 6.1 调整所有 client 的学习率（简单乘 0.99）
        lr_scheduler(rounds, client_nodes, args)

        # 6.2 Client 端：拉取当前全局模型 → 本地训练
        client_nodes, train_loss = Client_update(args, client_nodes, central_node)


        # 6.3 Client 端：在本地验证集上做个性化验证
        avg_client_acc,client_acc = Client_validate(args, client_nodes)

        print(args.server_method + args.client_method + ', averaged clients personalization acc is ', avg_client_acc)
        

        
        # 6.4 选择本轮参与聚合的客户端
        if args.select_ratio == 1.0:
            # 全部客户端都选
            select_list = [idx for idx in range(len(client_nodes))]
        else:
            # 部分随机选
            select_list = generate_selectlist(client_nodes, args.select_ratio)
 
        # 6.5 Server 端：进行聚合（FedAvg / FedAWA）
        start = time.perf_counter() 
     

        central_node = Server_update(args, central_node, client_nodes, select_list, size_weights,rounds_num=rounds)
        
        end = time.perf_counter() 

        # 6.6 用 server 的本地测试集评估“全局模型”性能
        acc = validate(args, central_node, which_dataset = 'local')
        print(args.server_method + args.client_method + ', global model test acc is ', acc)
        test_acc_recorder.append(acc)


        print('Running time: %s Seconds' % (end - start))
        avgtime.append(end - start)
        best_acc = max(test_acc_recorder)
        print("Current_Best test acc is:", best_acc)

        # 写入文件：round, 当前acc, best_acc, 本轮时间
        acc_log_file.write(f"{rounds + 1},{acc},{best_acc},{avgtime[-1]}\n")
        acc_log_file.flush()

        # 6.7 记录最后 10 轮的平均精度
        if rounds >= args.T - 10:
            final_test_acc_recorder.update(acc)

    # 7. 输出整体时间 & 最终精度统计
    print("Avg runing time:",np.mean(avgtime))

    # best acc
    best_acc = max(test_acc_recorder)
    print("Final_Best test acc is:", best_acc)

    # best top 10
    top_10_acc = sorted(test_acc_recorder, reverse=True)[:10]
    top_10_avg = np.mean(top_10_acc)
    top_10_std = np.std(top_10_acc)
    print("Top 10 test acc avg is:", top_10_avg)
    print("Top 10 test acc std is:", top_10_std)

    acc_log_file.close()