#compute the personalized accuracy
import numpy as np
import torch


def compute_acc_on_class_subset(model, dataloader, class_indices, return_count=False):
    """
    计算模型在指定类别子集上的准确率。

    Args:
        model: 要评估的模型
        dataloader: 通常是本地 val_local_dl 或全局 test_dl
        class_indices: 少数类的类别编号列表/数组，例如 [3, 5, 7]
        return_count: 若为 True，则返回 (acc, count)，其中 count 为用于计算的少数类样本数

    Returns:
        - 若 return_count=False: 返回 acc
        - 若 return_count=True : 返回 (acc, count)
    """

    model.eval()
    model.cuda()

    # 转成 tensor，便于做 mask
    class_indices = np.array(class_indices, dtype=np.int64)
    print(f"少数类别都有 {class_indices}")
    if len(class_indices) == 0:
        # 没有要评估的类别
        model.to("cpu")
        if return_count:
            return 0.0, 0
        else:
            return 0.0

    total = 0   # 本轮在这些少数类上的样本总数
    correct = 0 # 预测正确的样本数

    with torch.no_grad():
        for x, target in dataloader:
            x = x.cuda()
            target = target.to(dtype=torch.int64).cuda()

            # 选出标签属于这些类别的样本
            cls_tensor = torch.tensor(class_indices, device=target.device)
            # target: [N], cls_tensor: [K]
            # mask[i] = True 表示第 i 个样本属于少数类集合
            mask = (target.unsqueeze(1) == cls_tensor.unsqueeze(0)).any(dim=1)

            if mask.sum() == 0:
                continue

            x_sub = x[mask]
            target_sub = target[mask]

            out = model(x_sub)
            _, pred = torch.max(out.data, 1)

            # 本次 batch 中用于少数类评估的样本数
            batch_total = x_sub.size(0)
            batch_correct = (pred == target_sub).sum().item()

            total += batch_total
            correct += batch_correct

    model.to("cpu")
    print(f"本轮测试的测试集少数类样本数有 {total}")

    if total == 0:
        acc = 0.0
    else:
        acc = correct / total

    if return_count:
        return acc, total
    else:
        return acc

def compute_local_test_accuracy(model, dataloader, data_distribution):

    model.eval()

    total_label_num = np.zeros(len(data_distribution))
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
                total_label_num[true_label] += 1
                if correct_filter[i]:
                    correct_label_num[true_label] += 1
    personalized_correct = (correct_label_num * data_distribution).sum()
    personalized_total = (total_label_num * data_distribution).sum()
    
    model.to('cpu')
    return personalized_correct / personalized_total, generalized_correct / generalized_total

def compute_acc(net, test_data_loader):
    net.cuda()
    net.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch_idx, (x, target) in enumerate(test_data_loader):
            x, target = x.cuda(), target.to(dtype=torch.int64).cuda()
            out = net(x)
            _, pred_label = torch.max(out.data, 1)
            total += x.data.size()[0]
            correct += (pred_label == target.data).sum().item()
    net.to('cpu')
    return correct / float(total)

def evaluate_global_model(args, nets_this_round, global_model, val_local_dls, test_dl, data_distributions, best_val_acc_list, best_test_acc_list, benign_client_list):
    for net_id, _ in nets_this_round.items():
        if net_id in benign_client_list:
            val_local_dl = val_local_dls[net_id]
            data_distribution = data_distributions[net_id]

            val_acc = compute_acc(global_model, val_local_dl)
            personalized_test_acc, generalized_test_acc = compute_local_test_accuracy(global_model, test_dl, data_distribution)

            if val_acc > best_val_acc_list[net_id]:
                best_val_acc_list[net_id] = val_acc
                best_test_acc_list[net_id] = personalized_test_acc
            print('>> Client {} | Personalized Test Acc: {:.5f} | Generalized Test Acc: {:.5f}'.format(net_id, personalized_test_acc, generalized_test_acc))
    return np.array(best_test_acc_list)[np.array(benign_client_list)].mean()
