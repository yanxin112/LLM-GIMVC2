import os

os.environ["OMP_NUM_THREADS"] = '6'

import torch
import argparse

from util import set_seed
from runmodule import RunModule
from configure import get_default_config


dataset = {
    0: "HandWritten",  # this
    1: "aloideep3v",
    2: "Caltech101-7",
    3: "Fashion",
    4: "Scene-15",
    5: "BDGP",
}

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=int, default='0', help='dataset id')
parser.add_argument('--devices', type=str, default='1', help='gpu device ids')
parser.add_argument('--print_num', type=int, default='10', help='gap of print evaluations')
parser.add_argument('--test_time', type=int, default='20', help='number of test times')

args = parser.parse_args()
dataset = dataset[args.dataset]


def main():
    # Environments
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.devices)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # Configure
    config = get_default_config(dataset)
    config['print_num'] = args.print_num
    config['Dataset']['name'] = dataset

    # set seed
    set_seed(config['training']['seed'])

    # training module
    for config['training']['knn_c'] in [6, 8, 10, 12, 15, 18, 20, 25, 30]:
        config['training']['lambda_fl'] = 1
        for config['training']['lambda_gf'] in [0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000]:  # , 5, 10, 100, 500, 1000
            run = RunModule(config, device)
            print('knn_c: ' + str(run.cfg['training']['knn_c']))
            print('lambda_fl: ' + str(run.cfg['training']['lambda_fl']) + ', lambda_gf: ' + str(
                run.cfg['training']['lambda_gf']))
            run.pretrain_embedding()
            run.pretrain_transformer()
            run.train()


if __name__ == '__main__':
    main()
