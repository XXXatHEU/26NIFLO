import numpy as np
import torch
import torchvision
from torch.utils.data import Dataset
from torchvision import transforms
import copy
import os
import urllib.request
import zipfile
import shutil

def ensure_tinyimagenet(dataset_root="./Dataset"):
    """
    Make TinyImageNet ready for torchvision.datasets.ImageFolder.
    If not exists: download zip -> extract -> rebuild val folder structure.
    """
    url = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
    os.makedirs(dataset_root, exist_ok=True)

    zip_path = os.path.join(dataset_root, "tiny-imagenet-200.zip")
    out_dir = os.path.join(dataset_root, "tiny-imagenet-200")

    # 1) Download + Extract (only if dataset folder not present)
    if not os.path.isdir(out_dir):
        if not os.path.isfile(zip_path):
            print(f"[TinyImageNet] Downloading: {url}")
            print(f"[TinyImageNet] -> {zip_path}")
            urllib.request.urlretrieve(url, zip_path)

        print(f"[TinyImageNet] Extracting -> {dataset_root}")
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(dataset_root)

    # 2) Rebuild val: val/images + val_annotations.txt -> val/<class>/*.JPEG
    val_dir = os.path.join(out_dir, "val")
    img_dir = os.path.join(val_dir, "images")
    anno = os.path.join(val_dir, "val_annotations.txt")

    # Only rebuild if the original structure exists
    if os.path.isdir(img_dir) and os.path.isfile(anno):
        print("[TinyImageNet] Rebuilding val folder structure for ImageFolder...")
        with open(anno, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 2:
                    continue
                img_name, cls = parts[0], parts[1]
                src = os.path.join(img_dir, img_name)
                cls_dir = os.path.join(val_dir, cls)
                os.makedirs(cls_dir, exist_ok=True)
                dst = os.path.join(cls_dir, img_name)
                if os.path.exists(src) and not os.path.exists(dst):
                    shutil.move(src, dst)

        # Remove empty images dir if moved out
        if os.path.isdir(img_dir) and len(os.listdir(img_dir)) == 0:
            os.rmdir(img_dir)

    # 3) Sanity check (fail early with clear message)
    train_dir = os.path.join(out_dir, "train")
    if not os.path.isdir(train_dir):
        raise FileNotFoundError(f"[TinyImageNet] train folder missing: {train_dir}")

    return out_dir



# Subset function
class DatasetSplit(Dataset):
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = list(idxs)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image, label = self.dataset[self.idxs[item]] 
        return image, label
    
# Main data loader
class Data(object):
    def __init__(self, args):
        self.args = args
        node_num = args.node_num
        if args.dataset == 'cifar10':
            # Data enhancement: None
            tra_transformer = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ]
            )
            val_transformer = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ]
            )

            self.train_set = torchvision.datasets.CIFAR10(
                root="./Dataset/cifar/", train=True, download=True, transform=tra_transformer
            )
            if args.iid == 0:  # noniid
                random_state = np.random.RandomState(int(args.random_seed))
                num_indices = len(self.train_set)
                if args.dirichlet_alpha2:
                    groups, proportion = build_non_iid_by_dirichlet_hybrid(random_state=random_state, dataset=self.train_set, non_iid_alpha1=args.dirichlet_alpha,non_iid_alpha2=args.dirichlet_alpha2 ,num_classes=10, num_indices=num_indices, n_workers=node_num)  
                elif args.longtail_clients != 'none':
                    groups, proportion = build_non_iid_by_dirichlet_LT(random_state=random_state, dataset=self.train_set, lt_rho=args.longtail_clients, non_iid_alpha=args.dirichlet_alpha, num_classes=10, num_indices=num_indices, n_workers=node_num)  
                else:
                    groups, proportion = build_non_iid_by_dirichlet_new(random_state=random_state, dataset=self.train_set, non_iid_alpha=args.dirichlet_alpha, num_classes=10, num_indices=num_indices, n_workers=node_num)  
                self.train_loader = groups
                self.groups = groups
                self.proportion = proportion

            else:
                data_num = [int(50000/node_num) for _ in range(node_num)]
                splited_set = torch.utils.data.random_split(self.train_set, data_num)
                self.train_loader = splited_set

            self.test_set = torchvision.datasets.CIFAR10(
                root="./Dataset/cifar/", train=False, download=True, transform=val_transformer
            )

            self.test_loader = torch.utils.data.random_split(self.test_set, [int(len(self.test_set))])

        elif args.dataset == 'cifar100':
            # Data enhancement
            tra_transformer = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ]
            )
            val_transformer = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ]
            )

            self.train_set = torchvision.datasets.CIFAR100(
                root="./Dataset/cifar/", train=True, download=True, transform=tra_transformer
            )
            if args.iid == 0:  # noniid
                random_state = np.random.RandomState(int(args.random_seed))
                num_indices = len(self.train_set)
                if args.dirichlet_alpha2:
                    groups, proportion = build_non_iid_by_dirichlet_hybrid(random_state=random_state, dataset=self.train_set, non_iid_alpha1=args.dirichlet_alpha,non_iid_alpha2=args.dirichlet_alpha2 ,num_classes=100, num_indices=num_indices, n_workers=node_num)  
                else:
                    groups, proportion = build_non_iid_by_dirichlet_new(random_state=random_state, dataset=self.train_set, non_iid_alpha=args.dirichlet_alpha, num_classes=100, num_indices=num_indices, n_workers=node_num)  
                self.train_loader = groups
                self.groups = groups
                self.proportion = proportion
            else:
                data_num = [int(50000/node_num) for _ in range(node_num)]
                splited_set = torch.utils.data.random_split(self.train_set, data_num)
                self.train_loader = splited_set

            self.test_set = torchvision.datasets.CIFAR100(
                root="./Dataset/cifar/", train=False, download=True, transform=val_transformer
            )
            self.test_loader = torch.utils.data.random_split(self.test_set, [int(len(self.test_set))])

        elif args.dataset == 'svhn':
            tra_transformer = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])
            val_transformer = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])

            self.train_set = torchvision.datasets.SVHN(
                root="./Dataset/svhn/", split='train', download=True, transform=tra_transformer
            )
            self.test_set = torchvision.datasets.SVHN(
                root="./Dataset/svhn/", split='test', download=True, transform=val_transformer
            )

            # ✅ 关键：SVHN 没有 targets，只有 labels；你后面 Dirichlet 划分用的是 dataset.targets
            self.train_set.targets = self.train_set.labels
            self.test_set.targets = self.test_set.labels

            if args.iid == 0:
                random_state = np.random.RandomState(int(args.random_seed))
                num_indices = len(self.train_set)
                groups, proportion = build_non_iid_by_dirichlet_new(
                    random_state=random_state,
                    dataset=self.train_set,
                    non_iid_alpha=args.dirichlet_alpha,
                    num_classes=10,
                    num_indices=num_indices,
                    n_workers=node_num
                )
                self.train_loader = groups
                self.groups = groups
                self.proportion = proportion
            else:
                data_num = [int(len(self.train_set) / node_num) for _ in range(node_num)]
                splited_set = torch.utils.data.random_split(self.train_set, data_num)
                self.train_loader = splited_set

            self.test_loader = torch.utils.data.random_split(self.test_set, [int(len(self.test_set))])

        elif args.dataset == 'fmnist':
            # Data enhancement
            tra_transformer = transforms.Compose(
                [
                    transforms.ToTensor(),
                ]
            )
            val_transformer = transforms.Compose(
                [
                    transforms.ToTensor()
                ]
            )
            self.train_set = torchvision.datasets.FashionMNIST(
                root="./Dataset/FashionMNIST", train=True, download=True, transform=tra_transformer
            )
            if args.iid == 0:  # noniid
                random_state = np.random.RandomState(int(args.random_seed))
                num_indices = len(self.train_set)
                if args.dirichlet_alpha2:
                    groups, proportion = build_non_iid_by_dirichlet_hybrid(random_state=random_state, dataset=self.train_set, non_iid_alpha1=args.dirichlet_alpha,non_iid_alpha2=args.dirichlet_alpha2 ,num_classes=10, num_indices=num_indices, n_workers=node_num)
                else:
                    groups, proportion = build_non_iid_by_dirichlet_new(random_state=random_state, dataset=self.train_set, non_iid_alpha=args.dirichlet_alpha, num_classes=10, num_indices=num_indices, n_workers=node_num)
                self.train_loader = groups
                self.groups = groups
                self.proportion = proportion
            else:
                data_num = [int(60000/node_num) for _ in range(node_num)]
                splited_set = torch.utils.data.random_split(self.train_set, data_num)
                self.train_loader = splited_set

            self.test_set = torchvision.datasets.FashionMNIST(
                root="./Dataset/FashionMNIST", train=False, download=True, transform=val_transformer
            )
            self.test_loader = torch.utils.data.random_split(self.test_set, [int(len(self.test_set))])
        

        

        # elif args.dataset == 'tinyimagenet':
        #     # Data enhancement
        #     tra_transformer = transforms.Compose(
        #         [
        #             transforms.ToTensor(),
        #             transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        #         ]
        #     )
        #     val_transformer = transforms.Compose(
        #         [
        #             transforms.ToTensor(),
        #             transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        #         ]
        #     )
        #
        #     self.train_set = torchvision.datasets.ImageFolder(
        #         root='./Dataset/tiny-imagenet-200/train/',  transform=tra_transformer
        #     )
        #     if args.iid == 0:  # noniid
        #         random_state = np.random.RandomState(int(args.random_seed))
        #         num_indices = len(self.train_set)
        #         if args.dirichlet_alpha2:
        #             groups, proportion = build_non_iid_by_dirichlet_hybrid(random_state=random_state, dataset=self.train_set, non_iid_alpha1=args.dirichlet_alpha,non_iid_alpha2=args.dirichlet_alpha2 ,num_classes=200, num_indices=num_indices, n_workers=node_num)
        #         else:
        #             groups, proportion = build_non_iid_by_dirichlet_new(random_state=random_state, dataset=self.train_set, non_iid_alpha=args.dirichlet_alpha, num_classes=200, num_indices=num_indices, n_workers=node_num)
        #         self.train_loader = groups
        #         self.groups = groups
        #         self.proportion = proportion
        #     else:
        #         data_num = [int(100000/node_num) for _ in range(node_num)]
        #         splited_set = torch.utils.data.random_split(self.train_set, data_num)
        #         self.train_loader = splited_set
        #
        #     self.test_set = torchvision.datasets.ImageFolder(
        #         root="./Dataset/tiny-imagenet-200/val/", transform=val_transformer
        #     )
        #     self.test_loader = torch.utils.data.random_split(self.test_set, [int(len(self.test_set))])
        elif args.dataset == 'tinyimagenet100':
            tra_transformer = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ]
            )
            val_transformer = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ]
            )

            self.train_set = torchvision.datasets.ImageFolder(
                root='./Dataset/tiny-imagenet-100/train/', transform=tra_transformer
            )

            if args.iid == 0:  # noniid
                random_state = np.random.RandomState(int(args.random_seed))
                num_indices = len(self.train_set)
                if args.dirichlet_alpha2:
                    groups, proportion = build_non_iid_by_dirichlet_hybrid(
                        random_state=random_state,
                        dataset=self.train_set,
                        non_iid_alpha1=args.dirichlet_alpha,
                        non_iid_alpha2=args.dirichlet_alpha2,
                        num_classes=100,
                        num_indices=num_indices,
                        n_workers=node_num
                    )
                else:
                    groups, proportion = build_non_iid_by_dirichlet_new(
                        random_state=random_state,
                        dataset=self.train_set,
                        non_iid_alpha=args.dirichlet_alpha,
                        num_classes=100,
                        num_indices=num_indices,
                        n_workers=node_num
                    )
                self.train_loader = groups
                self.groups = groups
                self.proportion = proportion
            else:
                data_num = [int(len(self.train_set) / node_num) for _ in range(node_num)]
                splited_set = torch.utils.data.random_split(self.train_set, data_num)
                self.train_loader = splited_set

            self.test_set = torchvision.datasets.ImageFolder(
                root="./Dataset/tiny-imagenet-100/val/", transform=val_transformer
            )
            self.test_loader = torch.utils.data.random_split(self.test_set, [int(len(self.test_set))])

        #新版处理tinyimagenet的方法
        elif args.dataset == 'tinyimagenet':
            # Data enhancement
            tra_transformer = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ]
            )
            val_transformer = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ]
            )

            # ✅ 新增：自动下载 + 解压 + 整理val结构（ImageFolder可读）
            root = ensure_tinyimagenet("./Dataset")

            self.train_set = torchvision.datasets.ImageFolder(
                root=os.path.join(root, "train"), transform=tra_transformer
            )

            if args.iid == 0:  # noniid
                random_state = np.random.RandomState(int(args.random_seed))
                num_indices = len(self.train_set)
                if args.dirichlet_alpha2:
                    groups, proportion = build_non_iid_by_dirichlet_hybrid(
                        random_state=random_state,
                        dataset=self.train_set,
                        non_iid_alpha1=args.dirichlet_alpha,
                        non_iid_alpha2=args.dirichlet_alpha2,
                        num_classes=200,
                        num_indices=num_indices,
                        n_workers=node_num
                    )
                else:
                    groups, proportion = build_non_iid_by_dirichlet_new(
                        random_state=random_state,
                        dataset=self.train_set,
                        non_iid_alpha=args.dirichlet_alpha,
                        num_classes=200,
                        num_indices=num_indices,
                        n_workers=node_num
                    )
                self.train_loader = groups
                self.groups = groups
                self.proportion = proportion
            else:
                data_num = [int(100000 / node_num) for _ in range(node_num)]
                splited_set = torch.utils.data.random_split(self.train_set, data_num)
                self.train_loader = splited_set

            self.test_set = torchvision.datasets.ImageFolder(
                root=os.path.join(root, "val"), transform=val_transformer
            )

            # 这行你原本写法没问题（只是“包一层list”），保留即可
            self.test_loader = torch.utils.data.random_split(
                self.test_set, [int(len(self.test_set))]
            )



### Dirichlet noniid functions ###
def build_non_iid_by_dirichlet_hybrid(
    random_state = np.random.RandomState(0), dataset = 0, non_iid_alpha1 = 10, non_iid_alpha2 = 1, num_classes = 10, num_indices = 60000, n_workers = 10
):

    indicesbyclass = {}
    for i in range(num_classes):
        indicesbyclass[i] = []
    
    for idx, target in enumerate(dataset.targets):
        indicesbyclass[int(target)].append(idx)
    
    for i in range(num_classes):
        random_state.shuffle(indicesbyclass[i])
    
    partition = random_state.dirichlet(np.repeat(non_iid_alpha1, n_workers), num_classes).transpose()

    partition2 = random_state.dirichlet(np.repeat(non_iid_alpha2, n_workers/2), num_classes).transpose()

    new_partition1 = copy.deepcopy(partition[:int(n_workers/2)])

    sum_distr1 = np.sum(new_partition1, axis=0)

    diag_mat = np.diag(1 - sum_distr1)

    new_partition2 = np.dot(diag_mat, partition2.T).T

    client_partition = np.vstack((new_partition1, new_partition2))

    for i in range(len(client_partition)):
        for j in range(len(client_partition[i])):
            client_partition[i][j] = int(round(client_partition[i][j]*len(indicesbyclass[j])))
    
    client_partition_index = copy.deepcopy(client_partition)
    for i in range(len(client_partition)):
        for j in range(len(client_partition[i])):
            if i == 0:
                client_partition_index[i][j] = client_partition_index[i][j]
            elif i == len(client_partition) - 1:
                client_partition_index[i][j] = len(indicesbyclass[j])
            else:
                client_partition_index[i][j] = client_partition_index[i-1][j] + client_partition_index[i][j]
            
    dict_users = {}
    for i in range(n_workers):
        dict_users[i] = []
    
    for i in range(len(client_partition)):
        for j in range(len(client_partition[i])):
            if i == 0:
                dict_users[i].extend(indicesbyclass[j][:int(client_partition_index[i][j])])
            else:
                dict_users[i].extend(indicesbyclass[j][int(client_partition_index[i-1][j]) : int(client_partition_index[i][j])])
    
    for i in range(len(dict_users)):
        random_state.shuffle(dict_users[i])

    return dict_users, client_partition

def build_non_iid_by_dirichlet_new(
    random_state = np.random.RandomState(0), dataset = 0, non_iid_alpha = 10, num_classes = 10, num_indices = 60000, n_workers = 10
):

    indicesbyclass = {}
    for i in range(num_classes):
        indicesbyclass[i] = []
    
    for idx, target in enumerate(dataset.targets):
        indicesbyclass[int(target)].append(idx)
    
    for i in range(num_classes):
        random_state.shuffle(indicesbyclass[i])
    
    client_partition = random_state.dirichlet(np.repeat(non_iid_alpha, n_workers), num_classes).transpose()

    for i in range(len(client_partition)):
        for j in range(len(client_partition[i])):
            client_partition[i][j] = int(round(client_partition[i][j]*len(indicesbyclass[j])))
    
    client_partition_index = copy.deepcopy(client_partition)
    for i in range(len(client_partition)):
        for j in range(len(client_partition[i])):
            if i == 0:
                client_partition_index[i][j] = client_partition_index[i][j]
            elif i == len(client_partition) - 1:
                client_partition_index[i][j] = len(indicesbyclass[j])
            else:
                client_partition_index[i][j] = client_partition_index[i-1][j] + client_partition_index[i][j]
            
    dict_users = {}
    for i in range(n_workers):
        dict_users[i] = []
    
    for i in range(len(client_partition)):
        for j in range(len(client_partition[i])):
            if i == 0:
                dict_users[i].extend(indicesbyclass[j][:int(client_partition_index[i][j])])
            else:
                dict_users[i].extend(indicesbyclass[j][int(client_partition_index[i-1][j]) : int(client_partition_index[i][j])])
    
    for i in range(len(dict_users)):
        random_state.shuffle(dict_users[i])
    # print(dict_users.shape())
    # print(client_partition.shape())
    # exit()
    return dict_users, client_partition


def build_non_iid_by_dirichlet_LT(
    random_state = np.random.RandomState(0), dataset = 0,  lt_rho = 10.0, non_iid_alpha = 10, num_classes = 10, num_indices = 60000, n_workers = 10
):
    # generate indicesbyclass list
    indicesbyclass = {}
    for i in range(num_classes):
        indicesbyclass[i] = []
    for idx, target in enumerate(dataset.targets):
        indicesbyclass[int(target)].append(idx)

    # calculate the image per class for LT
    # reformulate the indicesbyclass according to the image per class
    imb_factor = 1/float(lt_rho)
    for _classes_idx in range(num_classes):
        num = int(len(indicesbyclass[_classes_idx]) * (imb_factor**(_classes_idx / (num_classes - 1.0))))
        random_state.shuffle(indicesbyclass[_classes_idx])
        indicesbyclass[_classes_idx] = indicesbyclass[_classes_idx][:num]
    
    client_partition = random_state.dirichlet(np.repeat(non_iid_alpha, n_workers), num_classes).transpose()

    for i in range(len(client_partition)):
        for j in range(len(client_partition[i])):
            client_partition[i][j] = int(round(client_partition[i][j]*len(indicesbyclass[j])))
    
    client_partition_index = copy.deepcopy(client_partition)
    for i in range(len(client_partition)):
        for j in range(len(client_partition[i])):
            if i == 0:
                client_partition_index[i][j] = client_partition_index[i][j]
            elif i == len(client_partition) - 1:
                client_partition_index[i][j] = len(indicesbyclass[j])
            else:
                client_partition_index[i][j] = client_partition_index[i-1][j] + client_partition_index[i][j]
            
    dict_users = {}
    for i in range(n_workers):
        dict_users[i] = []
    
    for i in range(len(client_partition)):
        for j in range(len(client_partition[i])):
            if i == 0:
                dict_users[i].extend(indicesbyclass[j][:int(client_partition_index[i][j])])
            else:
                dict_users[i].extend(indicesbyclass[j][int(client_partition_index[i-1][j]) : int(client_partition_index[i][j])])
    
    for i in range(len(dict_users)):
        random_state.shuffle(dict_users[i])

    return dict_users, client_partition
