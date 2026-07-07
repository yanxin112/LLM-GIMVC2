import os
import sys
import random

import numpy as np
import scipy.io as sio
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader

import util


def load_data(data_name):
    main_dir = sys.path[0]
    x_list = []
    y_list = []
    mat = sio.loadmat(os.path.join(main_dir, 'data', data_name + '.mat'))

    if data_name in ['HandWritten']:
        x_all = mat['X'][0]
        for view in range(5):
            x_list.append(x_all[view])
        y = np.squeeze(mat['Y']).astype('int')
        y_list.append(y)

    elif data_name in ['Caltech101-7', 'Caltech101-20']:
        x_all = mat['X'][0]
        for view in range(x_all.shape[0]):  # [3, 4]:
            x_list.append(x_all[view])
        y = np.squeeze(mat['Y']).astype('int')
        y_list.append(y)

    elif data_name in ['Reuters_dim10']:
        x_train = mat['x_train']
        x_test = mat['x_test']
        y = np.squeeze(np.hstack((mat['y_train'], mat['y_test']))).astype('int')

        for view in range(x_train.shape[0]):
            x_list.append(np.vstack((x_train[view], x_test[view])))

        y_list.append(y)

    elif data_name in ['aloideep3v', 'NH_face']:
        x_all = mat['X'][0]
        for view in range(x_all.shape[0]):
            x_list.append(x_all[view])
        y = np.squeeze(mat['truth']).astype('int')
        y_list.append(y)

    elif data_name in ['Scene-15']:
        x_all = mat['X'][0]
        for view in range(x_all.shape[0]):
            x_list.append(x_all[view])
        y_list.append(np.squeeze(mat['Y']))

    elif data_name in ['Fashion']:
        x_list.append(mat['X1'].reshape(10000, -1))
        x_list.append(mat['X2'].reshape(10000, -1))
        x_list.append(mat['X3'].reshape(10000, -1))
        y_list.append(np.squeeze(mat['Y']))

    elif data_name in ['BDGP']:
        x_list.append(mat['X1'])
        x_list.append(mat['X2'])
        y = np.squeeze(mat['Y']).astype('int')
        y_list.append(y)

    # switch y
    y = y_list[0]
    y = y - np.min(y)
    y_list[0] = y

    return x_list, y_list


def get_incomplete_idx(data_name, missing_rate):
    main_dir = sys.path[0]
    mat = sio.loadmat(os.path.join(main_dir, 'data', data_name + '_percentDel_' + str(missing_rate) + '.mat'))
    folds_data = mat['folds']
    inc_idx = np.array(folds_data[0, 0], 'int32')  # shape is [n x v]

    random.seed(1)
    total_sample_num = inc_idx.shape[0]
    sample_index = list(range(total_sample_num))
    random.shuffle(sample_index)
    sample_index = np.array(sample_index)

    return inc_idx[sample_index]


def norm_data(data_name, x_list):
    if data_name in ['HandWritten', 'NH_face', 'aloideep3v', 'Caltech101-7', 'Reuters_dim10', 'Scene-15', 'Fashion']:
        ss_list = [StandardScaler() for _ in range(len(x_list))]
        x_list_new = [ss_list[v].fit_transform(v_data.astype(np.float32)) for v, v_data in enumerate(x_list)]
    elif data_name in ['BDGP']:
        x_list_new = [util.normalize_row(x).astype('float32') for x in x_list]
    else:
        x_list_new = [x.astype('float32') for x in x_list]

    return x_list_new


class ComDataset(Dataset):
    def __init__(self, fea, inc, device):
        self.device = device
        self.fea = fea
        self.inc = inc

    def __getitem__(self, index):
        return [torch.from_numpy(x[index]).to(self.device) for x in self.fea], \
            torch.from_numpy(self.inc[index]).to(self.device), index

    def __len__(self):
        return self.fea[0].shape[0]


def get_loader(config, device):
    # load data from disk
    x, y = load_data(config['Dataset']['name'])
    y = y[0]

    # load incomplete idx
    inc_idx = get_incomplete_idx(config['Dataset']['name'], config['Dataset']['missing_rate'])

    # norm
    x = norm_data(config['Dataset']['name'], x)

    # mask invalid data
    masked_x = []
    for i, view in enumerate(x):
        # 为当前视图的特征创建掩码，将mask扩展到特征维度
        view_mask = inc_idx[:, i][:, np.newaxis]
        # 将特征矩阵与掩码相乘，实现特征置零
        masked_view = view * view_mask
        masked_x.append(masked_view.astype('float32'))

    # construct loader
    dataset = ComDataset(masked_x, inc_idx, device)
    data_loader = DataLoader(
        dataset,
        batch_size=config['Dataset']['batch_size'],
        shuffle=True
    )

    return data_loader, x, y, inc_idx, masked_x


def construct_transformer_pair(inc_idx):
    num_sample = inc_idx.shape[0]

    ret_pair = {}
    saved_map = {}
    inc_map = {}
    for i in range(num_sample):
        if saved_map.get(inc_idx[i].tostring()) is None:
            saved_map[inc_idx[i].tostring()] = util.generate_subset_pairs(inc_idx[i])

        if inc_map.get(inc_idx[i].tostring()) is None:
            inc_map[inc_idx[i].tostring()] = np.array(inc_idx[i])

        pair_value = saved_map[inc_idx[i].tostring()]
        tar_pair = (inc_map[inc_idx[i].tostring()], inc_map[inc_idx[i].tostring()])
        if len(pair_value) > 0:
            ret_pair[i] = pair_value + [tar_pair for _ in range(len(pair_value))]

    return ret_pair


def construct_transformer_data(emb, tf_pair):
    features = []
    target = []
    fea_idx = []
    tar_idx = []
    for key, values in tf_pair.items():
        ins = emb[:, key, :]
        for item in values:
            mask = np.tile(item[0], (ins.shape[1], 1)).T
            features.append((ins * mask).astype(np.float32))

            mask = np.tile(item[1], (ins.shape[1], 1)).T
            target.append((ins * mask).astype(np.float32))

            fea_idx.append(item[0])
            tar_idx.append(item[1])

    return features, target, np.array(fea_idx), np.array(tar_idx)


class TransformerDataset(Dataset):
    def __init__(self, emb, tf_pair, device):
        self.device = device
        self.features, self.target, self.fea_idx, self.tar_idx = construct_transformer_data(emb, tf_pair)

    def __getitem__(self, index):
        return torch.from_numpy(self.features[index]).to(self.device), \
            torch.from_numpy(self.target[index]).to(self.device), \
            torch.from_numpy(self.fea_idx[index]).to(self.device), \
            torch.from_numpy(self.tar_idx[index]).to(self.device), index

    def __len__(self):
        return self.fea_idx.shape[0]


def get_transformer_loader(emb, tf_pair, batch_size, device):
    dataset = TransformerDataset(emb, tf_pair, device)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


class TransformerDataset2(Dataset):
    def __init__(self, emb, inc_idx, device):
        self.device = device
        self.view_num = len(emb)
        self.inc = inc_idx
        self.features = [torch.from_numpy(fea).to(self.device) for fea in emb]
        self.features = torch.stack([features.unsqueeze(1) for features in self.features], dim=1).squeeze(2)

    def __getitem__(self, index):
        out_mask = self.inc[index]
        in_mask = torch.zeros_like(out_mask)
        while torch.sum(in_mask) == 0:
            in_mask = out_mask * torch.from_numpy(np.random.randint(2, size=self.view_num)).to(self.device)

        fea = self.features[index]
        mask_fea = fea * in_mask.unsqueeze(1).expand_as(fea).float()
        out_mask = self.inc[index]

        return mask_fea, fea, in_mask, out_mask, index

    def __len__(self):
        return self.features.shape[0]


def get_transformer_loader2(emb, inc_idx, batch_size, device):
    dataset = TransformerDataset2(emb, inc_idx, device)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


if __name__ == "__main__":
    from configure import get_default_config

    name = "aloideep3v"
    cfg = get_default_config(name)
    cfg['Dataset']['name'] = name
    loader, feas, labels, inc, masked_x = get_loader(cfg, 'cuda')

    for fea, inc, idx in loader:
        print(fea[0].shape, fea[1].shape)
        print(inc.shape)
        break

    print("111111111")
