import scipy.io as sio
import numpy as np
import os
import sys

from datasets import load_data, get_loader
from configure import get_default_config

dataset = {
    0: "HandWritten",  # this
    1: "aloideep3v",
    2: "Caltech101-7",
    3: "Reuters_dim10",
    4: "NH_face",
    5: "Fashion",
    6: "Scene-15",
    7: "BDGP",
}

# BSV
# # 4 method
data_name = dataset[1]
X, Y = load_data(data_name)
save_dict = {'X1': X[0], 'X2': X[1], 'X3': X[2], 'truth': Y}
# save_dict = {'X1': X[0], 'X2': X[1], 'X3': X[2], 'X4': X[3], 'X5': X[4], 'truth': Y}
# save_dict = {'X1': X[0], 'X2': X[1], 'X3': X[2], 'X4': X[3], 'X5': X[4], 'X6': X[5], 'truth': Y}
sio.savemat(data_name + '.mat', save_dict)

# HCP-IMSC
# # 3v
# dataset_name = dataset[5]
# cfg = get_default_config(dataset_name)
# cfg['Dataset']['name'] = dataset_name
# _, X, Y, mask, _ = get_loader(cfg, 'cpu')
#
# num_views = len(X)
# truelabel = [Y.copy() for _ in range(num_views)]
#
# missing_indices = [np.where(mask[:, i] == 0)[0] + 1 for i in range(num_views)]
#
# save_dict = {'X1': X[0], 'X2': X[1], 'X3': X[2],
#              'Y1': truelabel[0], 'Y2': truelabel[1], 'Y3': truelabel[2],
#              'M1': missing_indices[0], 'M2': missing_indices[1], 'M3': missing_indices[2]}
# sio.savemat(dataset_name + '.mat', save_dict)
#
# # 5v
# dataset_name = dataset[0]
# cfg = get_default_config(dataset_name)
# cfg['Dataset']['name'] = dataset_name
# _, X, Y, mask, _ = get_loader(cfg, 'cpu')
#
# num_views = len(X)
# truelabel = [Y.copy() for _ in range(num_views)]
#
# missing_indices = [np.where(mask[:, i] == 0)[0] + 1 for i in range(num_views)]
#
# save_dict = {'X1': X[0], 'X2': X[1], 'X3': X[2], 'X4': X[3], 'X5': X[4],
#              'Y1': truelabel[0], 'Y2': truelabel[1], 'Y3': truelabel[2], 'Y4': truelabel[3], 'Y5': truelabel[4],
#              'M1': missing_indices[0], 'M2': missing_indices[1], 'M3': missing_indices[2], 'M4': missing_indices[3], 'M5': missing_indices[4]}
# sio.savemat(dataset_name + '.mat', save_dict)
# #
# # 6v
# dataset_name = dataset[2]
# cfg = get_default_config(dataset_name)
# cfg['Dataset']['name'] = dataset_name
# _, X, Y, mask, _ = get_loader(cfg, 'cpu')
#
# num_views = len(X)
# truelabel = [Y.copy() for _ in range(num_views)]
#
# missing_indices = [np.where(mask[:, i] == 0)[0] + 1 for i in range(num_views)]
#
# save_dict = {'X1': X[0], 'X2': X[1], 'X3': X[2], 'X4': X[3], 'X5': X[4], 'X6': X[5],
#              'Y1': truelabel[0], 'Y2': truelabel[1], 'Y3': truelabel[2], 'Y4': truelabel[3], 'Y5': truelabel[4], 'Y6': truelabel[5],
#              'M1': missing_indices[0], 'M2': missing_indices[1], 'M3': missing_indices[2], 'M4': missing_indices[3], 'M5': missing_indices[4], 'M6': missing_indices[5]}
# sio.savemat(dataset_name + '.mat', save_dict)

# IMSR
# # 3v
# dataset_name = dataset[6]
# cfg = get_default_config(dataset_name)
# cfg['Dataset']['name'] = dataset_name
# _, X, Y, mask, _ = get_loader(cfg, 'cpu')
#
# mat = sio.loadmat(os.path.join(sys.path[0], 'data', dataset_name + '_percentDel_' + str(0.4) + '.mat'))
# folds_data = mat['folds']
#
# save_dict = {'X1': X[0], 'X2': X[1], 'X3': X[2],
#              'truth': Y,
#              'per': folds_data}
# sio.savemat(dataset_name + '.mat', save_dict)

# # 5v
# dataset_name = dataset[0]
# cfg = get_default_config(dataset_name)
# cfg['Dataset']['name'] = dataset_name
# _, X, Y, mask, _ = get_loader(cfg, 'cpu')
#
# mat = sio.loadmat(os.path.join(sys.path[0], 'data', dataset_name + '_percentDel_' + str(0.6) + '.mat'))
# folds_data = mat['folds']
#
# save_dict = {'X1': X[0], 'X2': X[1], 'X3': X[2], 'X4': X[3], 'X5': X[4],
#              'truth': Y,
#              'per': folds_data}
# sio.savemat(dataset_name + '.mat', save_dict)

# 6v
# dataset_name = dataset[2]
# cfg = get_default_config(dataset_name)
# cfg['Dataset']['name'] = dataset_name
# _, X, Y, mask, _ = get_loader(cfg, 'cpu')
#
# mat = sio.loadmat(os.path.join(sys.path[0], 'data', dataset_name + '_percentDel_' + str(0.5) + '.mat'))
# folds_data = mat['folds']
#
# save_dict = {'X1': X[0], 'X2': X[1], 'X3': X[2], 'X4': X[3], 'X5': X[4], 'X6': X[5],
#              'truth': Y,
#              'per': folds_data}
# sio.savemat(dataset_name + '.mat', save_dict)


# SCSL
# # 3v
# dataset_name = dataset[5]
# cfg = get_default_config(dataset_name)
# cfg['Dataset']['name'] = dataset_name
# cfg['Dataset']['missing_rate'] = 0.5
# _, X, Y, mask, mask_X = get_loader(cfg, 'cpu')
#
# num_views = len(X)
# missing_indices = [np.where(mask[:, i] == 1)[0] + 1 for i in range(num_views)]
#
# save_dict = {'X1': mask_X[0], 'X2': mask_X[1], 'X3': mask_X[2], 'Y': Y,
#              'M1': missing_indices[0], 'M2': missing_indices[1], 'M3': missing_indices[2]}
# sio.savemat(dataset_name + '.mat', save_dict)

# # 6v
# dataset_name = dataset[2]
# cfg = get_default_config(dataset_name)
# cfg['Dataset']['name'] = dataset_name
# cfg['Dataset']['missing_rate'] = 0.5
# _, X, Y, mask, mask_X = get_loader(cfg, 'cpu')
#
# num_views = len(X)
# missing_indices = [np.where(mask[:, i] == 1)[0] + 1 for i in range(num_views)]
#
# save_dict = {'X1': mask_X[0], 'X2': mask_X[1], 'X3': mask_X[2], 'X4': mask_X[3], 'X5': mask_X[4], 'X6': mask_X[5],
#              'Y': Y,
#              'M1': missing_indices[0], 'M2': missing_indices[1], 'M3': missing_indices[2],
#              'M4': missing_indices[3], 'M5': missing_indices[4], 'M6': missing_indices[5]}
# sio.savemat(dataset_name + '.mat', save_dict)
#
# # 5v
# dataset_name = dataset[0]
# cfg = get_default_config(dataset_name)
# cfg['Dataset']['name'] = dataset_name
# cfg['Dataset']['missing_rate'] = 0.5
# _, X, Y, mask, mask_X = get_loader(cfg, 'cpu')
#
# num_views = len(X)
# missing_indices = [np.where(mask[:, i] == 1)[0] + 1 for i in range(num_views)]
#
# save_dict = {'X1': mask_X[0], 'X2': mask_X[1], 'X3': mask_X[2], 'X4': mask_X[3], 'X5': mask_X[4],
#              'Y': Y,
#              'M1': missing_indices[0], 'M2': missing_indices[1], 'M3': missing_indices[2],
#              'M4': missing_indices[3], 'M5': missing_indices[4]}
# sio.savemat(dataset_name + '.mat', save_dict)

print("111111")
