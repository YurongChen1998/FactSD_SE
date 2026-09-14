##############################################################################
####                             Yurong Chen                              ####
####                      chenyurong1998 AT outlook.com                   ####
####                           Hunan University                           ####
####                       Happy Coding Happy Ending                      ####
##############################################################################

import os
import re
from copy import deepcopy
import torch
import numpy as np
from func import (
    FactorAlignment,
    configure_determinism,
    get_lambda_encoding,
    get_positional_encoding,
    grid_downsample,
    grid_upsample,
    replace_nondeterministic_modules,
    shrink,
    ss_tv_loss,
    svd_decomposition,
)
import scipy.io as sio
from model.model_loader import low_rank_model_load
import warnings
import Results.metric as final_metric

warnings.filterwarnings("ignore")
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def ADMM_Iter(noisy_data, X_ori, args, index=None, save_path=None):
    # -------------------- Initialization -------------------- #
    if args.ds == 1:
        noisy_data = grid_downsample(noisy_data)
        l = grid_upsample(noisy_data.to(device))
    else:
        l = noisy_data.to(device)
    u1 = torch.zeros_like(l).to(device)
    s = torch.zeros_like(l).to(device)
    rho, lambda_R, rank = args.rho, args.lambda_R, args.rank
    iter_num, train_iter, R_iter = args.iter_num, args.LR_iter, args.R_iter
    save_intermediate = getattr(args, "save_intermediate", False)
    truth_tensor = X_ori.permute(2, 0, 1).to(device) if X_ori is not None else None
    metric_evaluator = (
        final_metric.ReconstructionMetrics(X_ori.detach().cpu().numpy())
        if X_ori is not None else None
    )

    # ---------------- Residual-safeguard settings ---------------- #
    use_residual_safeguard = getattr(args, "residual_safeguard", True)
    safeguard_q = getattr(args, "safeguard_q", 0.99)  # 0 < q <= 1
    safeguard_eps = 1e-12
    tau0 = None

    configure_determinism(getattr(args, "deterministic", False))

    # Optional reproducibility controls
    seed = getattr(args, "seed", None)
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    if getattr(args, "reset_model_weights", False):
        weight_path = "Results/model_weights.pth"
        if os.path.exists(weight_path):
            os.remove(weight_path)

    # Preserve optional warm starts, but keep all subsequent checkpoints in memory.
    checkpoint_state = {}
    if os.path.exists("Results/model_weights.pth"):
        checkpoint_state.update(torch.load("Results/model_weights.pth", map_location=device))

    # Factor coordinates are local to this reconstruction; no state crosses runs.
    power_iterations = getattr(args, "svd_power_iterations", 0)
    if type(power_iterations) is not int or power_iterations not in (0, 1, 2):
        raise ValueError("svd_power_iterations must be 0, 1, or 2")
    initializer = svd_decomposition
    if power_iterations:
        def initializer(value, retained_rank):
            return svd_decomposition(value, retained_rank, power_iterations=power_iterations)

    if getattr(args, "align_factors", False):
        aligner = FactorAlignment()
        unaligned_initializer = initializer

        def initializer(value, retained_rank):
            return aligner(*unaligned_initializer(value, retained_rank))

    reg_noise_std = getattr(args, "reg_noise_std", 1.0 / 30.0)
    spectral_encoding_levels = getattr(args, "spectral_encoding_levels", 6)
    if type(spectral_encoding_levels) is not int or spectral_encoding_levels not in (6, 8):
        raise ValueError("spectral_encoding_levels must be 6 or 8")

    # ----------------------- Iteration ---------------------- #
    for it in range(iter_num):
        # -------- Update x and s
        l, u1, noisy_data = l.to(device), u1.to(device), noisy_data.to(device)
        if args.ds == 1:
            x = (grid_upsample(noisy_data - grid_downsample(s)) + rho * (l + u1)) / (1 + rho)
            s = grid_upsample(shrink(noisy_data - grid_downsample(x), 10))
        else:
            x = (noisy_data - s + rho * (l + u1)) / (1 + rho)
            s = shrink(noisy_data - x, 10)

        # -------- Update l
        temp_l = x - u1
        temp_l = temp_l.permute(2, 0, 1).unsqueeze(0)
        # Keep initialization here: skipping it changes the random-number sequence
        # used by SVD and input perturbations, even when weights are overwritten.
        im_net, spec_net = low_rank_model_load(rank, args.num_C, spectral_encoding_levels)
        if getattr(args, "deterministic", False):
            for network in im_net + spec_net:
                replace_nondeterministic_modules(network)
        iter_num, lambda_R = train_iter, lambda_R * 0.99

        if checkpoint_state:
            im_net[0].load_state_dict(checkpoint_state["im_net"])
            spec_net[0].load_state_dict(checkpoint_state["spec_net"])
            iter_num = R_iter
            R_iter = int(R_iter * 0.98)
            print("----------------------- Load model weights -----------------------")

        learning_rate = getattr(args, "learning_rate", 1e-3)
        if it > 0:
            learning_rate = getattr(args, "refinement_learning_rate", learning_rate)
        training_options = {
            "image_noise_std": getattr(args, "image_noise_std", reg_noise_std),
            "spectral_noise_std": getattr(args, "spectral_noise_std", reg_noise_std),
            "learning_rate": learning_rate,
            "spectral_encoding_levels": spectral_encoding_levels,
            "checkpoint_before_step": getattr(args, "checkpoint_before_step", False),
        }
        out, loss_y_iter = Low_Rank_Decomposition_PnP(
            truth_tensor,
            temp_l,
            noisy_data.permute(2, 0, 1).unsqueeze(0),
            im_net,
            spec_net,
            iter_num,
            lambda_R,
            rank,
            args.mixed,
            args.ds,
            initializer=initializer,
            training_options=training_options,
            checkpoint_state=checkpoint_state,
            metric_evaluator=metric_evaluator,
        )

        l_raw = out.squeeze(0).permute(1, 2, 0).to(device)
        v_k = x - u1
        residual = l_raw - v_k
        residual_norm = torch.linalg.vector_norm(residual.detach())

        if use_residual_safeguard:
            if tau0 is None:
                tau0 = residual_norm.clone()
            tau_k = tau0 * (safeguard_q**it)

            gamma_k = torch.clamp(tau_k / (residual_norm + safeguard_eps), max=1.0)
            l = v_k + gamma_k * residual
        else:
            l = l_raw

        # -------- Update Dual Variable u1
        u1 = u1 - rho * (l - x)

        # -------- Evaluation
        x_rec = l + s
        observer = getattr(args, "_observer", None)
        if observer is not None:
            observer(it, x_rec, locals())
        reconstruction = None
        if metric_evaluator is not None:
            reconstruction = x_rec.detach().cpu().numpy()
            r_psnr, r_ssim, r_sam = metric_evaluator.evaluate(reconstruction)
            filename = f"K{it + 1}_PSNR_{r_psnr:.3f}_SSIM_{r_ssim:.3f}_SAM_{r_sam:.3f}.mat"
            print("Iter {}".format(it + 1), f"Recon PSNR: {r_psnr:.3f}",
                  f"Recon SSIM: {r_ssim:.3f}", f"Recon SAM: {r_sam:.3f}")
        else:
            filename = f"K{it + 1}.mat"
            print("Iter {}".format(it + 1), f"Fitting loss: {loss_y_iter:.6f}")
        rho = rho * 1.2

        if save_path is not None and (
            save_intermediate or it + 1 == args.iter_num
        ):
            if reconstruction is None:
                reconstruction = x_rec.detach().cpu().numpy()
            sio.savemat(
                os.path.join(save_path, filename), {"x_rec": reconstruction}
            )
            for old_name in os.listdir(save_path):
                same_iteration = old_name == f"K{it + 1}.mat" or old_name.startswith(f"K{it + 1}_")
                # Prune previous iteration outputs only after the final save succeeds.
                iteration_file = re.fullmatch(
                    r"K[0-9]+(?:_PSNR_[^_]+_SSIM_[^_]+_SAM_[^_]+)?\.mat", old_name
                )
                if iteration_file and (same_iteration or not save_intermediate) and old_name != filename:
                    os.remove(os.path.join(save_path, old_name))
    return x_rec


def Low_Rank_Decomposition_PnP(
    truth_tensor,
    temp_l,
    noisy_data,
    im_net,
    spec_net,
    iter_num,
    lambda_R,
    rank,
    mixed,
    ds,
    initializer=None,
    training_options=None,
    checkpoint_state=None,
    metric_evaluator=None,
):
    # Direct callers retain a single checkpoint file written after fitting.
    # ADMM supplies its own dictionary, avoiding disk I/O throughout the run.
    save_checkpoint = checkpoint_state is None
    checkpoint_state = {} if checkpoint_state is None else checkpoint_state
    training_options = training_options or {}
    checkpoint_before_step = training_options.get("checkpoint_before_step", False)
    if type(checkpoint_before_step) is not bool:
        raise ValueError("checkpoint_before_step must be a boolean")
    initializer = initializer or svd_decomposition
    image_noise_std = training_options.get("image_noise_std", 1.0 / 30.0)
    spectral_noise_std = training_options.get("spectral_noise_std", 1.0 / 30.0)
    best_loss = float("inf")
    loss_fn = torch.nn.L1Loss().to(device)
    loss_l2 = torch.nn.MSELoss().to(device)
    _, Band, H, W = temp_l.shape
    mean_temp_l = torch.mean(temp_l, dim=1, keepdim=True)
    spectral_diff = temp_l - mean_temp_l
    if mixed:
        if ds == 1:
            noisy_data = temp_l
        mean_noisy_data = torch.mean(noisy_data, dim=1, keepdim=True)
        spectral_diff_noisy = noisy_data - mean_noisy_data
        im_input, spec_input = initializer(spectral_diff_noisy, rank)
    else:
        im_input, spec_input = initializer(spectral_diff, rank)
    im_input = im_input.to(device)
    spec_input = spec_input.to(device)

    im_net[0].train()
    spec_net[0].train()
    net_params = list(im_net[0].parameters()) + list(spec_net[0].parameters())
    input_params = [im_input] + [spec_input]
    im_input_temp = im_input.detach().clone()
    spec_input_temp = spec_input.detach().clone()
    params = net_params + input_params
    optimizer = torch.optim.AdamW(lr=training_options.get("learning_rate", 1e-3), params=params)

    pe = get_positional_encoding(H, W, L=4).unsqueeze(0).to(device)  # [1, 2L*2, H, W]
    lambda_pe = get_lambda_encoding(Band, L=training_options.get("spectral_encoding_levels", 6)).to(
        device
    )
    if metric_evaluator is None and truth_tensor is not None and iter_num >= 200:
        metric_evaluator = final_metric.ReconstructionMetrics(
            truth_tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
        )

    for idx in range(iter_num):
        im_input_perturbed = im_input + im_input_temp.normal_() * image_noise_std
        spec_input_perturbed = spec_input + spec_input_temp.normal_() * spectral_noise_std
        im_input_perturbed = torch.cat([im_input_perturbed, pe], dim=1)
        spec_input_perturbed = torch.cat([spec_input_perturbed, lambda_pe], dim=1)

        U_img0 = im_net[0](im_input_perturbed)
        V0 = spec_net[0](spec_input_perturbed)
        U0 = U_img0.reshape(-1, rank, H * W).permute(0, 2, 1)
        model_out0 = torch.bmm(U0, V0)
        model_out0 = model_out0.reshape(H, W, Band).to(device)
        model_out0 = model_out0.permute(2, 0, 1).unsqueeze(0)

        loss_1 = ss_tv_loss(model_out0)
        if mixed:
            loss_ = 5 * loss_fn(spectral_diff_noisy, model_out0) + 0.1 * loss_l2(
                spectral_diff.float(), model_out0.float()
            )  # For Mixed Noise
            model_out0 = model_out0 + mean_temp_l
        else:
            loss_ = 100 * loss_l2(
                spectral_diff.float(), model_out0.float()
            )  # For Gaussian or Gaussian/Possion Noise
            model_out0 = model_out0 + mean_temp_l

        loss = loss_ + lambda_R * (loss_1)

        optimizer.zero_grad()
        loss.backward()
        if not checkpoint_before_step:
            optimizer.step()

        fitting_loss = loss_.item()
        if fitting_loss < best_loss:
            best_loss = fitting_loss
            best_hs_recon = model_out0.detach()
            # state_dict tensors alias live weights/buffers; copy them so later
            # optimizer steps and BatchNorm updates cannot change this snapshot.
            checkpoint_state.update(deepcopy({
                "im_net": im_net[0].state_dict(),
                "spec_net": spec_net[0].state_dict(),
            }))

        if checkpoint_before_step:
            optimizer.step()

        if (idx + 1) % 200 == 0 and metric_evaluator is not None:
            SAM = metric_evaluator.sam(
                model_out0.squeeze(0).permute(1, 2, 0).detach().cpu().numpy(),
            )
            print(
                "Lowrank--Iter {}, x_loss:{:.4f}, 1_loss:{:.4f}, SAM:{:.3f}".format(
                    idx + 1, loss_.detach().cpu().numpy(), loss_1.detach().cpu().numpy(), SAM
                )
            )

    if save_checkpoint:
        torch.save(checkpoint_state, "Results/model_weights.pth")
    print("----------------------------------------------")
    return best_hs_recon, best_loss
