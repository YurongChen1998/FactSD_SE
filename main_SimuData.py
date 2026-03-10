##############################################################################
####                             Yurong Chen                              ####
####                      chenyurong1998 AT outlook.com                   ####
####                           Hunan University                           ####
####                       Happy Coding Happy Ending                      ####
##############################################################################

import os
os.environ["KMP_DUPLICATE_LIB_OK"]  =  "TRUE"
import cv2
import torch
import argparse
import numpy as np
from func import *
import scipy.io as sio
import matplotlib.pyplot as plt
from optimization import ADMM_Iter
import warnings
import Results.metric as final_metric

warnings.filterwarnings('ignore')
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
np.random.seed(1234)

#-----------------------Opti. Configuration -----------------------#
parser = argparse.ArgumentParser()
parser.add_argument('--iter_num', default = 15,             help="Maximum number of iterations")
parser.add_argument('--lambda_',  default = 0.03,           help="Facotr of the deep Low-rank regularization")
parser.add_argument('--LR_iter',  default = 800,            help="Training epochs of deep Low-rank networks")
parser.add_argument('--R_iter',   default = 400,            help="Reduced Training epochs of deep Low-rank networks")
parser.add_argument('--lambda_R', default = 0.03,           help="Factor of TV/SSTV regularization in DLD")
parser.add_argument('--num_C',    default = 32,             help="The number of channels in im_net")
parser.add_argument('--rank',     default = 11,             help="Rank of hyperspectral images")
parser.add_argument('--mixed',    default = 0,              help="Mixed noise mode")
parser.add_argument('--ds',       default = 0,              help="Downsampling mode")
args = parser.parse_args()


#----------------------- Data Configuration -----------------------#
dataset_dir = './Dataset/'
# 'PS_ball_data''          ----    noisy_type: (Gaussian_)Noisy_RHSI_20-40
# 'CM_layer10'             ----    noisy_type: (Gaussian_)Noisy_RHSI_20-40 
# 'Cell_Layer10_mixed'     ----    noisy_type:            Noisy_RHSI_1-6
data_list = ['CM_layer10']
noisy_type = 'Gaussian_Noisy_RHSI_20'

for data_name in data_list:
    results_dir = './Results/' + data_name + '/'
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    matfile = dataset_dir + '/' + data_name + '.mat'

    data_truth = torch.from_numpy(sio.loadmat(matfile)['HR_RHSI'])
    noisy_data = torch.from_numpy(sio.loadmat(matfile)[noisy_type])
    print(torch.mean(data_truth), torch.mean(noisy_data))

    #-------------------------- Optimization --------------------------#
    if data_name == 'PS_ball_data':
        if noisy_type in ['Gaussian_Noisy_RHSI_20']:
            args.rank, args.lambda_, args.lambda_R = 2, 0.001, 1e-4
        elif noisy_type in ['Noisy_RHSI_20']:
            args.rank, args.lambda_, args.lambda_R = 2, 0.01, 1e-4
        elif noisy_type in ['Gaussian_Noisy_RHSI_30', 'Noisy_RHSI_30']:
            args.rank, args.lambda_, args.lambda_R = 3, 0.01, 1e-4
        elif noisy_type in ['Noisy_RHSI_40']:
            args.rank, args.lambda_R = 3, 2e-4
        elif noisy_type in ['Gaussian_Noisy_RHSI_40']:
            args.rank, args.lambda_R = 4, 3e-4
    elif data_name == 'CM_layer10':
        args.LR_iter, args.R_iter = 1800, 600
        if noisy_type in ['Gaussian_Noisy_RHSI_20', 'Noisy_RHSI_20']:
            args.rank, args.lambda_, args.lambda_R = 10, 0.001, 1e-2
        elif noisy_type in ['Gaussian_Noisy_RHSI_30', 'Noisy_RHSI_30']:
            args.rank, args.lambda_, args.lambda_R = 10, 0.001, 1e-2
        elif noisy_type in ['Gaussian_Noisy_RHSI_40', 'Noisy_RHSI_40']:
            args.rank, args.lambda_, args.lambda_R = 10, 0.01, 2e-2
    elif data_name == 'Cell_Layer10_mixed':
        args.rank, args.lambda_, args.lambda_R, args.LR_iter, args.R_iter, args.num_C, args.mixed = 11, 0.001, 1e-2, 4400, 1200, 64, 1
        #args.ds, args.lambda_ = 1, 0.1
    else:
        args.LR_iter, args.R_iter = 4000, 1600
        args.rank, args.lambda_, args.lambda_R = 12, 0.001, 1e-3

    x_rec = ADMM_Iter(noisy_data.to(device), data_truth.to(device), args, index = data_name, save_path = results_dir)
    if os.path.exists('./Results/model_weights.pth'):
        os.remove('./Results/model_weights.pth')