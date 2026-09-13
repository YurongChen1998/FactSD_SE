##############################################################################
####                             Yurong Chen                              ####
####                      chenyurong1998 AT outlook.com                   ####
####                           Hunan University                           ####
####                       Happy Coding Happy Ending                      ####
##############################################################################

import cv2
import math
import os
import torch
from torch import nn
import numpy as np
from pytorch_msssim import ssim
import time
import scipy.io as sio
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load_config(path):
    """Read YAML parameters."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def get_settings(data_name, input_key, config=None):
    """Merge shared defaults, dataset parameters and the selected case."""
    config = load_config(ROOT / "config.yaml") if config is None else config
    dataset = config["datasets"][data_name]
    case = next(case for case in dataset["cases"].values() if case["input_key"] == input_key)
    settings = {**config.get("defaults", {}), **dataset.get("parameters", {}), **case}
    settings.pop("input_key")
    return settings


def load_experiments(args, data_list, noisy_type, dataset_dir, argv=()):
    """Keep main defaults for the matching scene; load other presets on demand."""
    metadata = {"config", "case", "data_dir", "output_dir", "data_name", "noisy_type"}
    defaults = {name: value for name, value in vars(args).items() if name not in metadata}
    explicit = {token.split("=", 1)[0] for token in argv if token.startswith("--")}
    overrides = {name: value for name, value in defaults.items() if "--" + name in explicit}
    config_path = (args.config or ROOT / "config.yaml").resolve()
    config = None
    selected = [(name, noisy_type, None) for name in data_list]
    if args.case:
        config = load_config(config_path)
        data_name, case = args.case.rsplit("__", 1)
        input_key = config["datasets"][data_name]["cases"][case]["input_key"]
        selected = [(data_name, input_key, args.case)]
    experiments = []
    for data_name, input_key, case_id in selected:
        use_yaml = (
            (data_name, input_key) != (args.data_name, args.noisy_type)
            or args.case is not None or args.config is not None
        )
        if use_yaml:
            config = load_config(config_path) if config is None else config
            settings = get_settings(data_name, input_key, config)
            if case_id is None:
                case_id = next(
                    f"{data_name}__{case}" for case, values in config["datasets"][data_name]["cases"].items()
                    if values["input_key"] == input_key
                )
        else:
            settings = defaults.copy()
        settings.update(overrides)
        output = args.output_dir or ROOT / "Results" / data_name / input_key
        if args.output_dir is not None and len(selected) > 1:
            output = output / data_name / input_key
        experiments.append(dict(
            data_name=data_name, input_key=input_key, settings=settings,
            data_dir=(args.data_dir or ROOT / dataset_dir).resolve(), output=output.resolve(),
            case_id=case_id, config_path=config_path if use_yaml else None,
        ))
    return experiments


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


def svd_decomposition(temp_l, rank, oversample=0, power_iterations=0):
    if type(power_iterations) is not int or power_iterations not in (0, 1, 2):
        raise ValueError("power_iterations must be 0, 1, or 2")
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
    for _ in range(power_iterations):
        Z, _ = torch.linalg.qr(A.T @ Q, mode='reduced')
        Q, _ = torch.linalg.qr(A @ Z, mode='reduced')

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


def configure_determinism(enabled):
    if not enabled:
        return
    if torch.cuda.is_available() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (
        ":4096:8",
        ":16:8",
    ):
        raise RuntimeError(
            "Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before importing torch, or use main_SimuData.py."
        )
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def reflection_axis(x, left, right, axis):
    axis %= x.ndim
    length = x.shape[axis]
    if not (0 <= left < length and 0 <= right < length):
        raise ValueError("Reflection padding must be nonnegative and smaller than input length.")
    parts = []
    if left:
        parts.append(x.narrow(axis, 1, left).flip((axis,)))
    parts.append(x)
    if right:
        parts.append(x.narrow(axis, length - right - 1, right).flip((axis,)))
    return torch.cat(parts, dim=axis) if len(parts) > 1 else x


class ReflectionPad1d(nn.Module):
    def __init__(self, padding):
        super().__init__()
        self.padding = (padding, padding) if isinstance(padding, int) else tuple(padding)

    def forward(self, x):
        return reflection_axis(x, *self.padding, -1)


class ReflectionPad2d(nn.Module):
    def __init__(self, padding):
        super().__init__()
        self.padding = (padding,) * 4 if isinstance(padding, int) else tuple(padding)

    def forward(self, x):
        left, right, top, bottom = self.padding
        return reflection_axis(reflection_axis(x, left, right, -1), top, bottom, -2)


def linear_double_axis(x, axis):
    axis %= x.ndim
    length = x.shape[axis]
    previous = torch.cat((x.narrow(axis, 0, 1), x.narrow(axis, 0, length - 1)), dim=axis)
    following = torch.cat((x.narrow(axis, 1, length - 1), x.narrow(axis, length - 1, 1)), dim=axis)
    even = 0.75 * x + 0.25 * previous
    odd = 0.75 * x + 0.25 * following
    shape = list(x.shape)
    shape[axis] *= 2
    return torch.stack((even, odd), dim=axis + 1).reshape(shape)


class LinearUpsample2x(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, x):
        out = linear_double_axis(x, -1)
        return linear_double_axis(out, -2) if self.mode == "bilinear" else out


class SpatialMean(nn.Module):
    def forward(self, x):
        return x.mean(dim=(-2, -1), keepdim=True)


def replace_nondeterministic_modules(module):
    counts = {"reflection1d": 0, "reflection2d": 0, "upsample": 0, "global_average": 0}

    def visit(parent):
        for name, child in list(parent.named_children()):
            replacement = None
            if isinstance(child, nn.ReflectionPad1d):
                replacement = ReflectionPad1d(child.padding)
                counts["reflection1d"] += 1
            elif isinstance(child, nn.ReflectionPad2d):
                replacement = ReflectionPad2d(child.padding)
                counts["reflection2d"] += 1
            elif isinstance(child, nn.Upsample) and child.mode in ("linear", "bilinear"):
                if (
                    child.size is not None
                    or child.scale_factor not in (2, 2.0)
                    or child.align_corners not in (None, False)
                ):
                    raise ValueError(
                        "Only the current scale_factor=2, align_corners=False architecture is supported."
                    )
                replacement = LinearUpsample2x(child.mode)
                counts["upsample"] += 1
            elif isinstance(child, nn.AdaptiveAvgPool2d) and child.output_size in (1, (1, 1)):
                replacement = SpatialMean()
                counts["global_average"] += 1
            if replacement is not None:
                setattr(parent, name, replacement)
            else:
                visit(child)

    visit(module)
    return counts


class FactorAlignment:
    """Keep equivalent factor coordinates consistent across PnP iterations."""

    def __init__(self):
        self.previous = None

    def reset(self):
        self.previous = None

    @torch.no_grad()
    def __call__(self, spatial, spectral):
        rank = spatial.shape[1]
        current = spatial.reshape(rank, -1)
        if self.previous is not None:
            assert self.previous.shape == current.shape
            cross = self.previous.double() @ current.double().T
            left, _, right = torch.linalg.svd(cross, full_matrices=False)
            rotation = (left @ right).to(current.dtype)
            current = rotation @ current
            spatial = current.reshape_as(spatial)
            spectral = (rotation @ spectral.squeeze(0)).unsqueeze(0)
        self.previous = current.detach().clone()
        return spatial, spectral


if __name__ == '__main__':
    data_name = 'CM_layer10/DLD_sceneCM_layer10_26.913_0.863_0.992_0.017.mat'
    matfile = './Results/' + data_name
    data_truth = torch.from_numpy(sio.loadmat(matfile)['x_rec'])
    data_truth = data_truth.permute([2, 0, 1]).unsqueeze(0)
    im_input, spec_input = svd_decomposition(data_truth, 15)
    sio.savemat('./Results/Init_Lowrank_matrix.mat',{'U_img': im_input.detach().cpu().numpy(), 'V': spec_input.detach().cpu().numpy()})
