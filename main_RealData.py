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
parser.add_argument('--LR_iter',  default = 1800,           help="Training epochs of deep Low-rank networks")
parser.add_argument('--R_iter',   default = 400,            help="Reduced Training epochs of deep Low-rank networks")
parser.add_argument('--lambda_R', default = 0.03,           help="Factor of TV/SSTV regularization in DLD")
parser.add_argument('--num_C',    default = 32,             help="The number of channels in im_net")
parser.add_argument('--rank',     default = 11,             help="Rank of hyperspectral images")
parser.add_argument('--mixed',    default = 0,              help="Mixed noise mode")
parser.add_argument('--ds',       default = 0,              help="Downsampling mode")
args = parser.parse_args()


#----------------------- Data Configuration -----------------------#
# For ps ball scene
dataset_dir = '../Raman_Denoising_Dataset/PSBall_data/'
data_list = ['PS_ball_S1']
noisy_type = 'Noisy_RHSI'
#data_list = ['PS_ball']
#noisy_type = 'Noisy_RHSI_10'

for data_name in data_list:
    results_dir = './Results/' + data_name + '/'
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    matfile = dataset_dir + '/' + data_name + '.mat'

    if data_name == 'PS_ball_S1':
        data_truth = torch.from_numpy(sio.loadmat(matfile)['HR_RHSI']) / 81 #552 
        noisy_data = torch.from_numpy(sio.loadmat(matfile)[noisy_type]) / 15 #53
    else:
        data_truth = torch.from_numpy(sio.loadmat(matfile)['HR_RHSI']) / 552 
        noisy_data = torch.from_numpy(sio.loadmat(matfile)[noisy_type]) / 53
    print(torch.mean(data_truth), torch.mean(noisy_data))

    #-------------------------- Optimization --------------------------#
    if noisy_type in ['Noisy_RHSI_10', 'Noisy_RHSI']:
        args.rank, args.lambda_R = 3, 0.01
    else:
        print(15*'=', 'Check noise type', 15*'=')
    
    x_rec = ADMM_Iter(noisy_data.to(device), data_truth.to(device), args, index = data_name, save_path = results_dir)
    if os.path.exists('./Results/model_weights.pth'):
        os.remove('./Results/model_weights.pth')