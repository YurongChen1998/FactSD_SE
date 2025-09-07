##############################################################################
####                             Yurong Chen                              ####
####                      chenyurong1998 AT outlook.com                   ####
####                           Hunan University                           ####
####                       Happy Coding Happy Ending                      ####
##############################################################################

import cv2
import math
import torch
import numpy as np
from pytorch_msssim import ssim
import time
import scipy.io as sio
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def ssim_(data, recon):
    C1 = (0.01 * 1) ** 2
    C2 = (0.03 * 1) ** 2
    data = data.astype(np.float64)
    recon = recon.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(data, -1, window)[5:-5, 5:-5]  # valid
    mu2 = cv2.filter2D(recon, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(data ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(recon ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(data * recon, -1, window)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                                            (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


def calculate_ssim(data, recon, border=0):
    if not data.shape == recon.shape:
        raise ValueError('Data size must have the same dimensions!')
    if not data.dtype == recon.dtype:
        data, recon = data.float(), recon.float()
        
    h, w = data.shape[:2]
    data = data[border:h - border, border:w - border]
    recon = recon[border:h - border, border:w - border]
    if data.ndim == 2:
        return ssim_(data, recon)
    elif data.ndim == 3:
        return ssim(torch.unsqueeze(data, 0).permute(3, 0, 1, 2), torch.unsqueeze(recon, 0).permute(3, 0, 1, 2), data_range=1).data
     

def calculate_psnr(data, recon):
    mse = torch.mean((recon - data)**2)
    if mse == 0:
        return 100
    Pixel_max = 1.
    return 20 * torch.log10(Pixel_max / torch.sqrt(mse))
   
    
def tv_loss(input_t):
    input_t = input_t.squeeze(0).permute(1, 2, 0)
    temp1 = torch.cat((input_t[1:, :, :], input_t[-1, :, :].unsqueeze(0)), 0)
    temp2 = torch.cat((input_t[:, 1:, :], input_t[:, -1, :].unsqueeze(1)), 1)
    temp1_, temp2_ = temp1 - input_t, temp2 - input_t
    tv = torch.abs(temp1_) + torch.abs(temp2_)
    return tv.mean()
    
      
def ss_tv_loss(input_t):
    '''
    input_t = input_t.squeeze(0).permute(1, 2, 0)
    temp3 = torch.cat((input_t[:, :, 1:], input_t[:, :, -1].unsqueeze(2)), 2)
    temp3_ = temp3 - input_t
    tv = torch.abs(temp3_)  
    return tv.mean()
    '''
    input_t = input_t.squeeze(0).permute(1, 2, 0)
    temp1 = torch.cat((input_t[1:, :, :], input_t[-1, :, :].unsqueeze(0)), 0)
    temp2 = torch.cat((input_t[:, 1:, :], input_t[:, -1, :].unsqueeze(1)), 1)
    temp3 = torch.cat((input_t[:, :, 1:], input_t[:, :, -1].unsqueeze(2)), 2)
    temp1_, temp2_, temp3_ = temp1 - input_t, temp2 - input_t, temp3 - input_t
    tv = torch.abs(temp1_) + torch.abs(temp2_) + torch.abs(temp3_)
    tv2 = (temp1_)**2 + (temp2_)**2 + (temp3_)**2

    if False:
        imgx = torch.abs(temp1_)
        imgx = imgx[:, :, 20].detach().cpu().numpy()
        imgy = torch.abs(temp2_)
        imgy = imgy[:, :, 20].detach().cpu().numpy()
        cv2.imshow('S', np.hstack((imgx*100, imgy*100)))
        cv2.waitKey(1)   
    return tv.mean() - 0.5*tv2.mean()


def shrink(x, _lambda):
    u = torch.sign(x) * torch.clamp(x - 1/_lambda, 0)
    return u


def TV_denoiser(x, _lambda, n_iter_max):
    dt = 0.24
    N = x.shape
    idx = torch.arange(1, N[0]+1)
    idx[-1] = N[0]-1
    iux = torch.arange(-1, N[0]-1)
    iux[0] = 0
    ir = torch.arange(1, N[1]+1)
    ir[-1] = N[1]-1
    il = torch.arange(-1, N[1]-1)
    il[0] = 0
    p1 = torch.zeros_like(x)
    p2 = torch.zeros_like(x)
    divp = torch.zeros_like(x)

    for i in range(n_iter_max):
        z = divp - x*_lambda
        z1 = z[:,ir] - z
        z2 = z[idx,:] - z
        denom_2d = 1 + dt*torch.sum(z1**2 + z2**2)
        p1 = (p1+dt*z1)/denom_2d
        p2 = (p2+dt*z2)/denom_2d
        divp = p1-p1[:,il] + p2 - p2[iux,:]
    u = x - divp/_lambda
    return u


def get_input(tensize, const=10.0):
    inp = torch.rand(tensize)/const
    inp = torch.autograd.Variable(inp, requires_grad=True).to(device)
    inp = torch.nn.Parameter(inp)
    return inp


def get_positional_encoding(H, W, L=4):
    """
    Returns tensor of shape [2L*2, H, W], for sin/cos on x and y.
    """
    yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing='ij')
    coords = torch.stack([xx, yy], dim=0)  # [2, H, W]
    pe_list = []
    for i in range(L):
        for fn in [torch.sin, torch.cos]:
            pe_list.append(fn((2.0 ** i) * np.pi * coords))  # [2, H, W]
    pe = torch.cat(pe_list, dim=0)  # [2L*2, H, W]
    return pe


def get_lambda_encoding(Band, L=6):
    """
    Returns positional encoding of shape [1, 2L, Band],
    to be concatenated along the channel dimension.
    """
    lambdas = torch.linspace(0, 1, Band).view(1, 1, Band)  # [1, 1, Band]
    pe_list = []
    for i in range(L):
        for fn in [torch.sin, torch.cos]:
            pe = fn((2.0 ** i) * np.pi * lambdas)  # [1, 1, Band]
            pe_list.append(pe)
    pe_tensor = torch.cat(pe_list, dim=1)  # [1, 2L, Band]
    return pe_tensor



def add_noise(data):
    case = 1
    noiselevel = 0.1
    H, W, B = data.shape
    noisy_data = torch.zeros_like(data)
    if case == 1:
        for i in range(B):
            noisy_data[:,:,i] = data[:,:,i] + noiselevel*torch.randn(H, W)
    return noisy_data



from sklearn.utils.extmath import randomized_svd
def svd_decompositionV0(temp_l, rank):
    _, Band, H, W = temp_l.shape
    matrix = temp_l.contiguous().reshape(Band, H * W)
    matrix_np = matrix.cpu().numpy()
    U, S, Vt = randomized_svd(matrix_np, n_components=rank, n_iter=5, random_state=42)
    U = torch.from_numpy(U)  # [Band, rank]
    S = torch.from_numpy(S)  # [rank]
    V = torch.from_numpy(Vt).T  # [H*W, rank]
    U_scaled = U * S.unsqueeze(0)  # [Band, rank]
    spec_input = U_scaled.T.unsqueeze(0)  # [1, rank, Band]
    im_input = V.T.view(1, rank, H, W)    # [1, rank, H, W]
    return im_input.float(), spec_input.float()



'''
def svd_decomposition(temp_l, rank):
    b_time = time.time()
    _, Band, H, W = temp_l.shape
    matrix = temp_l.contiguous().reshape(Band, H * W)
    U, S, Vh = torch.pca_lowrank(matrix, q=rank)
    U_scaled = U * S.unsqueeze(0)
    spec_input = U_scaled.T.unsqueeze(0)
    im_input = Vh.T.view(1, rank, H, W) 
    e_time = time.time()
    print(20*'=', e_time-b_time)
    return im_input.float(), spec_input.float()
'''


def svd_decomposition(temp_l, rank, oversample=0):
    #b_time = time.time()
    _, Band, H, W = temp_l.shape
    A = temp_l.contiguous().view(Band, H * W)  # [Band, N]
    N = H * W
    k = rank + oversample

    # Step 1: Random projection
    device = A.device
    Omega = torch.randn(N, k, device=device, dtype=A.dtype)  # [N, k]
    Y = A @ Omega  # [Band, k]

    # Step 2: QR decomposition
    Q, _ = torch.linalg.qr(Y, mode='reduced')  # Q: [Band, k]

    # Step 3: Small matrix B
    B = Q.T @ A  # [k, N]

    # Step 4: SVD on B
    U_tilde, S, Vh = torch.linalg.svd(B, full_matrices=False)  # U_tilde: [k, k], Vh: [k, N]

    # Step 5: Reconstruct U
    U = Q @ U_tilde  # [Band, k]

    # Optional: scale U with S for downstream usage
    U_scaled = U * S.unsqueeze(0)  # [Band, k]

    # Shape formatting
    spec_input = U_scaled.T.unsqueeze(0)         # [1, k, Band]
    im_input = Vh.view(1, rank, H, W)[:,:rank]   # [1, k, H, W]
    #e_time = time.time()
    #print(20*'=', e_time-b_time)
    return im_input.float(), spec_input.float()


def grid_downsample(hsi, row_step=2):
    return hsi[::row_step, :, :].to(device)


def grid_upsample(hsi):
    H, W, C = hsi.shape
    out = torch.zeros((2*H, W, C), dtype=hsi.dtype, device=device)
    out[::2, :, :] = hsi.to(device)
    out[1:-1:2, :, :] = 0.5 * (out[0:-2:2, :, :] + out[2::2, :, :])
    out[-1, :, :] = out[-2, :, :]
    return out.to(device)


if __name__ == '__main__':
    data_name = 'CM_layer10/DLD_sceneCM_layer10_26.913_0.863_0.992_0.017.mat'
    matfile = './Results/' + data_name
    data_truth = torch.from_numpy(sio.loadmat(matfile)['x_rec'])
    data_truth = data_truth.permute([2, 0, 1]).unsqueeze(0)
    im_input, spec_input = svd_decomposition(data_truth, 15)
    sio.savemat('./Results/Init_Lowrank_matrix.mat',{'U_img': im_input.detach().cpu().numpy(), 'V': spec_input.detach().cpu().numpy()})