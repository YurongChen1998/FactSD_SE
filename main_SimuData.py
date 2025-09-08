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
parser.add_argument('--iter_num', default = 20,             help="Maximum number of iterations")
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
dataset_dir = '../Raman_Denoising_Dataset/Simu_data/'
# 'PS_ball_data (Pure)' (noisy_type: Noisy_RHSI_10 to Noisy_RHSI_40 & Gaussian_Noisy_RHSI_10 to Gaussian_Noisy_RHSI_40)
# 'CM_layer10' (noisy_type: Noisy_RHSI_10 to Noisy_RHSI_40 & Gaussian_Noisy_RHSI_10 to Gaussian_Noisy_RHSI_40)
# 'Cell_Layer10_mixed' (noisy_type: Noisy_RHSI_1 to Noisy_RHSI_6)
data_list = ['Cell_Layer10_mixed']                  
noisy_type = 'Noisy_RHSI_6'

for data_name in data_list:
    results_dir = './Results/' + data_name + '/'
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    matfile = dataset_dir + '/' + data_name + '.mat'

    data_truth = torch.from_numpy(sio.loadmat(matfile)['HR_RHSI'])
    noisy_data = torch.from_numpy(sio.loadmat(matfile)[noisy_type])
    print(torch.mean(data_truth), torch.mean(noisy_data))

    #-------------------------- Optimization --------------------------#
    if data_name == 'PS_ball_data (Pure)':
        if noisy_type in ['Gaussian_Noisy_RHSI_10', 'Noisy_RHSI_10']:
            args.rank, args.lambda_R = 3, 0.0002
        elif noisy_type in ['Gaussian_Noisy_RHSI_20', 'Noisy_RHSI_20']:
            args.rank, args.lambda_R = 3, 0.0005
        elif noisy_type in ['Noisy_RHSI_30']:
            args.rank, args.lambda_R = 7, 0.002
        elif noisy_type in ['Gaussian_Noisy_RHSI_30', 'Gaussian_Noisy_RHSI_40', 'Noisy_RHSI_40']:
            args.rank, args.lambda_R = 5, 0.0005
        else:
            print(15*'=', 'Check noise type', 15*'=')
    elif data_name == 'CM_layer10':
        args.LR_iter = 1800
        if noisy_type in ['Gaussian_Noisy_RHSI_10', 'Noisy_RHSI_10']:
            args.rank, args.lambda_R = 5, 0.000
        elif noisy_type in ['Gaussian_Noisy_RHSI_20', 'Noisy_RHSI_20']:
            args.rank, args.lambda_R = 15, 0.005
        elif noisy_type in ['Gaussian_Noisy_RHSI_30', 'Noisy_RHSI_30']:
            args.rank, args.lambda_R = 15, 0.01
        elif noisy_type in ['Gaussian_Noisy_RHSI_40', 'Noisy_RHSI_40']:
            args.rank, args.lambda_R = 16, 0.02
        else:
            print(15*'=', 'Check noise type', 15*'=')
    elif data_name == 'Cell_Layer10_mixed':
        args.lambda_, args.rank, args.LR_iter, args.R_iter, args.num_C, args.mixed = 0.01, 16, 4000, 1200, 64, 1
        #args.lambda_, args.ds = 0.1, 1

    x_rec = ADMM_Iter(noisy_data.to(device), data_truth.to(device), args, index = data_name, save_path = results_dir)
    if os.path.exists('./Results/model_weights.pth'):
        os.remove('./Results/model_weights.pth')