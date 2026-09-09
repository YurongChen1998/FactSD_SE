##############################################################################
####                             Yurong Chen                              ####
####                      chenyurong1998 AT outlook.com                   ####
####                           Hunan University                           ####
####                       Happy Coding Happy Ending                      ####
##############################################################################

import os
import torch
torch.cuda.current_device()
import numpy as np
from func import *
import scipy.io as sio
from model.utils import MSIQA
from model.model_loader import low_rank_model_load
import warnings
import Results.metric as final_metric
from thop import profile

warnings.filterwarnings('ignore')
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def ADMM_Iter(noisy_data, X_ori, args, index = None, save_path = None):
    # -------------------- Initialization -------------------- #
    if args.ds == 1:
        noisy_data = grid_downsample(noisy_data)
        l = grid_upsample(noisy_data.to(device))
    else:
        l = noisy_data.to(device)
    u1 = torch.zeros_like(l).to(device)
    s = torch.zeros_like(l).to(device)
    loss_y_min = 30
    rho, lambda_R, rank = args.rho, args.lambda_R, args.rank
    iter_num, train_iter, R_iter = args.iter_num, args.LR_iter, args.R_iter
    truth_tensor = X_ori.permute(2, 0, 1).to(device)

    # ---------------- Residual-safeguard settings ---------------- #
    use_residual_safeguard = getattr(args, 'residual_safeguard', True)
    safeguard_q = getattr(args, 'safeguard_q', 0.99)  # 0 < q <= 1
    safeguard_eps = 1e-12
    tau0 = None

    # Optional reproducibility controls
    seed = getattr(args, 'seed', None)
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    if getattr(args, 'reset_model_weights', False):
        weight_path = 'Results/model_weights.pth'
        if os.path.exists(weight_path):
            os.remove(weight_path)

    # ----------------------- Iteration ---------------------- #
    for it in range(iter_num):
        # -------- Updata x and s
        l, u1, noisy_data = l.to(device), u1.to(device), noisy_data.to(device)
        if args.ds == 1:
            x = (grid_upsample(noisy_data - grid_downsample(s)) + rho*(l + u1)) / (1 + rho)
            s = grid_upsample(shrink(noisy_data - grid_downsample(x), 10))
        else:
            x = (noisy_data - s + rho*(l + u1)) / (1 + rho)
            s = shrink(noisy_data - x, 10)

        # -------- Updata l
        temp_l = x - u1
        temp_l = temp_l.permute(2, 0, 1).unsqueeze(0)
        im_net, spec_net = low_rank_model_load(rank, args.num_C)
        iter_num, lambda_R = train_iter, lambda_R*0.99

        if os.path.exists('Results/model_weights.pth'):
            im_net[0].load_state_dict(torch.load('Results/model_weights.pth')['im_net'])
            spec_net[0].load_state_dict(torch.load('Results/model_weights.pth')['spec_net'])
            iter_num = R_iter
            R_iter = int(R_iter * 0.98)
            print('----------------------- Load model weights -----------------------')
            
        out, loss_y_iter = Low_Rank_Decomposition_PnP(truth_tensor, temp_l, noisy_data.permute(2, 0, 1).unsqueeze(0), im_net, spec_net, iter_num, lambda_R, rank, args.mixed, args.ds)

        l_raw = out.squeeze(0).permute(1, 2, 0).to(device)
        v_k = x - u1
        residual = l_raw - v_k
        residual_norm = torch.linalg.vector_norm(residual.detach())

        if use_residual_safeguard:
            if tau0 is None:
                tau0 = residual_norm.clone()
            tau_k = tau0 * (safeguard_q ** it)

            gamma_k = torch.clamp(
                tau_k / (residual_norm + safeguard_eps),
                max=1.0
            )
            l = v_k + gamma_k * residual
        else:
            l = l_raw
        
        # -------- Updata Dual Variable u1
        u1 = u1 - rho*(l - x)
        
        # -------- Evaluation
        x_rec = l+s
        r_psnr = final_metric.calculate_psnr(X_ori.cpu().numpy(), x_rec.cpu().numpy())
        r_sam = final_metric.calculate_sam(X_ori.cpu().numpy(), x_rec.cpu().numpy())
        rho = rho * 1.2
        print('Iter {}'.format(it+1), f"Recon PSNR: {r_psnr:.3f}", f"Recon SAM: {r_sam:.3f}")
        
        if loss_y_iter < loss_y_min:
            loss_y_min = loss_y_iter
            sio.savemat(save_path + 'K{}_{:.3f}_{:.3f}.mat'.format(it, r_psnr, r_sam),{'x_rec': x_rec.detach().cpu().numpy()})
    return x_rec
    
  
def Low_Rank_Decomposition_PnP(truth_tensor, temp_l, noisy_data, im_net, spec_net, iter_num, lambda_R, rank, mixed, ds):   
    reg_noise_std = 1.0/30.0
    loss_array = np.zeros(iter_num)
    best_loss = float('inf')
    loss_fn = torch.nn.L1Loss().to(device)
    loss_l2 = torch.nn.MSELoss().to(device)
    Band, H, W = truth_tensor.shape
    mean_temp_l = torch.mean(temp_l, dim=1, keepdim=True).repeat(1, temp_l.shape[1], 1, 1)
    spectral_diff = temp_l-mean_temp_l
    if mixed:
        if ds == 1:
            noisy_data = temp_l
        mean_noisy_data = torch.mean(noisy_data, dim=1, keepdim=True).repeat(1, noisy_data.shape[1], 1, 1)
        spectral_diff_noisy = noisy_data-mean_noisy_data
        im_input, spec_input = svd_decomposition(spectral_diff_noisy, rank)
    else:
        im_input, spec_input = svd_decomposition(spectral_diff, rank)
    im_input = im_input.to(device) #get_input([1, rank, H, W]).to(device)
    spec_input = spec_input.to(device) #get_input([1, rank, Band]).to(device)
    #sio.savemat('./Results/Init_Lowrank_matrix.mat',{'U_img': im_input.detach().cpu().numpy(), 'V': spec_input.detach().cpu().numpy()})     
    
    '''
    reconstructed_image = torch.bmm(im_input.reshape(-1, rank, H*W).permute(0, 2, 1), spec_input)
    reconstructed_image = reconstructed_image.view(1, H, W, Band).squeeze(0).permute(2, 0, 1) + mean_temp_l.squeeze(0)
    r_psnr = final_metric.calculate_psnr(truth_tensor.cpu().numpy(), reconstructed_image.cpu().numpy())
    r_ssim = final_metric.calculate_ssim(truth_tensor.cpu().numpy(), reconstructed_image.cpu().numpy())
    r_fsim = final_metric.calculate_feature_sim(truth_tensor.cpu().numpy(), reconstructed_image.cpu().numpy())
    r_sam = final_metric.calculate_sam(truth_tensor.cpu().numpy(), reconstructed_image.cpu().numpy())
    print(f"SVD Recon PSNR: {r_psnr:.3f}", f"Recon SSIM: {r_ssim:.3f}", f"Recon FSIM: {r_fsim:.3f}", f"Recon SAM: {r_sam:.3f}")
    '''

    im_net[0].train()
    spec_net[0].train()
    net_params = list(im_net[0].parameters()) + list(spec_net[0].parameters())
    input_params = [im_input] + [spec_input]
    im_input_temp = im_input.detach().clone()
    spec_input_temp = spec_input.detach().clone()
    params = net_params + input_params
    optimizer = torch.optim.AdamW(lr=1e-3, params=params)

    pe = get_positional_encoding(H, W, L=4).unsqueeze(0).to(device)  # [1, 2L*2, H, W]
    lambda_pe = get_lambda_encoding(Band, L=6).to(device)

    #flops0, model_size0 = profile(im_net[0], inputs = (torch.cat([im_input, pe], dim=1), ))
    #print('------- FLOPs: {:.3f} G'.format(flops0/1000**3), '------- Model Size: {:.3f} MB'.format(model_size0/1024**2))
    #flops1, model_size1 = profile(spec_net[0], inputs = (torch.cat([spec_input, lambda_pe], dim=1), ))
    #print('------- FLOPs: {:.3f} G'.format(flops1/1000**3), '------- Model Size: {:.3f} MB'.format(model_size1/1024**2))
    #print('------- T FLOPs: {:.3f} G'.format((flops0+flops1)/1000**3), '------- T Model Size: {:.3f} MB'.format((model_size0+model_size1)/1024**2))

    for idx in range(iter_num):
        im_input_perturbed = im_input + im_input_temp.normal_()*reg_noise_std
        spec_input_perturbed = spec_input + spec_input_temp.normal_()*reg_noise_std
        im_input_perturbed = torch.cat([im_input_perturbed, pe], dim=1)
        spec_input_perturbed = torch.cat([spec_input_perturbed, lambda_pe], dim=1)

        U_img0 = im_net[0](im_input_perturbed)
        V0 = spec_net[0](spec_input_perturbed)
        U0 = U_img0.reshape(-1, rank, H*W).permute(0, 2, 1)
        model_out0 = torch.bmm(U0, V0)
        model_out0 = model_out0.reshape(H, W, Band).to(device)
        model_out0 = model_out0.permute(2, 0, 1).unsqueeze(0)
            
        loss_1 = ss_tv_loss(model_out0)
        if mixed:
            loss_ = 5*loss_fn(spectral_diff_noisy, model_out0) + 0.1*loss_l2(spectral_diff.float(), model_out0.float()) # For Mixed Noise
            model_out0 = model_out0+mean_temp_l
        else:
            loss_ = 100*loss_l2(spectral_diff.float(), model_out0.float()) # For Guassian or Gaussian/Possion Noise
            model_out0 = model_out0+mean_temp_l
            
        loss = loss_ + lambda_R*(loss_1)
        loss_array[idx] = loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if loss_.item() < best_loss:
            best_loss = loss_.item()
            best_hs_recon = model_out0.detach()
            torch.save({'im_net': im_net[0].state_dict(), 'spec_net': spec_net[0].state_dict()}, 'Results/model_weights.pth')
            #sio.savemat('./Results/Lowrank_matrix.mat',{'U_img0': U_img0.detach().cpu().numpy(), 'V0': V0.detach().cpu().numpy()})
                
        if (idx+1)%200==0:
            SAM = final_metric.calculate_sam(truth_tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy(), model_out0.squeeze(0).permute(1, 2, 0).detach().cpu().numpy())
            print('Lowrank--Iter {}, x_loss:{:.4f}, 1_loss:{:.4f}, SAM:{:.3f}'.format(idx+1, loss_.detach().cpu().numpy(), loss_1.detach().cpu().numpy(), SAM))
        
        if False:
            im_idx = idx%Band
            with torch.no_grad():
                U_img_ = truth_tensor[im_idx, :, :].squeeze().detach().cpu().numpy()
                img = model_out0[0, im_idx, :, :].squeeze().detach().cpu().numpy()
                noise_img = mean_temp_l[0, im_idx, :, :].squeeze().detach().cpu().numpy()
                
                cv2.imshow('Band', np.sqrt(abs(np.hstack((U_img_*5, img*2, noise_img*2)))))
                cv2.waitKey(1)
                
    print('----------------------------------------------')
    return best_hs_recon, best_loss
