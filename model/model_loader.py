import torch
import os
import torch.nn as nn
from model.LRNet import Deep_Image_Prior_Network
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def low_rank_model_load(rank, num_C, spectral_encoding_levels=6):
    im_net = Deep_Image_Prior_Network(rank+16, 'skip', 'reflection',
                            upsample_mode= 'bilinear',
                            skip_n33d=num_C,
                            skip_n33u=num_C,
                            skip_n11=16,
                            num_scales=3,
                            n_channels=rank).to(device)

    spec_net0 = Deep_Image_Prior_Network(rank+2*spectral_encoding_levels, 'skip1d', 'reflection',
                            upsample_mode='linear',
                            skip_n33d=32,
                            skip_n33u=32,
                            skip_n11=16,
                            num_scales=2,
                            n_channels=rank).to(device)

    return [im_net], [spec_net0]
