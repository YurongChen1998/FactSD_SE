<div align="center">

# FactSD

### Raman Hyperspectral Image Denoising with Factorized Deep Priors

**Low-rank structure · Spatial and spectral networks · Optimization per observation**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](#installation)
[![CUDA](https://img.shields.io/badge/CUDA-GPU_required-76B900?style=flat-square&logo=nvidia&logoColor=white)](#installation)
[![Data](https://img.shields.io/badge/Data-Download-00897B?style=flat-square)](#data-and-downloads)

[Overview](#overview) · [Installation](#installation) · [Data](#data-and-downloads) · [Quick Start](#quick-start) · [Evaluation](#evaluation) · [Citation](#citation)

</div>

---

## Overview

FactSD is a research implementation for denoising Raman hyperspectral images. It combines low-rank spectral structure with spatial and spectral deep priors, fitting two untrained neural networks to each noisy observation through alternating optimization.

The spatial network represents coefficient images, and the spectral network represents their associated spectral factors. Their product forms a low-rank reconstruction. Spatial--spectral regularization and observation-consistency updates guide the reconstruction, while a residual safeguard controls the magnitude of each network-based update.

| Component | Purpose |
| :--- | :--- |
| **Low-rank factorization** | Represents the spectral cube using a compact set of spatial and spectral factors. |
| **Spatial deep prior** | Models the coefficient images using a multiscale 2D network. |
| **Spectral deep prior** | Models the spectral factors using a multiscale 1D network. |
| **Positional encoding** | Supplies spatial coordinates and spectral positions to the networks. |
| **Spatial--spectral regularization** | Encourages structured variations across spatial locations and spectral bands. |
| **Alternating optimization** | Combines the learned representation with observation-consistency updates. |

### Conceptual workflow

```mermaid
flowchart LR
    Y[Noisy Raman cube] --> I[Centered low-rank initialization]
    I --> U[Spatial network<br/>2D coefficient images]
    I --> V[Spectral network<br/>1D spectral factors]
    U --> F[Factor reconstruction<br/>and mean restoration]
    V --> F
    F --> A[Regularized outer update<br/>with residual safeguard]
    Y --> A
    A --> X[Reconstructed Raman cube]
    A -. Next iteration .-> I
    classDef input fill:#eaf2ff,stroke:#5c83c5,color:#182b49;
    classDef prior fill:#e8f5ef,stroke:#4b9475,color:#183d30;
    classDef output fill:#f1ebff,stroke:#8a6ab7,color:#3b275b;
    class Y,I input;
    class U,V,F,A prior;
    class X output;
```

For a cube with height $H$, width $W$, and $B$ spectral bands, the factor representation can be written as

$$
L = UV + m\mathbf{1}_{B}^{\mathsf T},
\qquad
U\in\mathbb{R}^{HW\times r},\quad
V\in\mathbb{R}^{r\times B},
$$

where $r$ is the factorization rank and $m$ contains the per-pixel spectral means restored after factor reconstruction. The factor inputs are initialized from the current estimate, and the networks are fitted to the current observation; FactSD does not require an externally pretrained model.

> The supplied experiment scripts also load a reference cube for monitoring and evaluation. The reference does not enter the network-fitting loss, but it is required by the current script interface.

## Repository structure

```text
FactSD_SE/
├── main_SimuData.py             # Simulated PS, cell, and mixed-noise experiments
├── main_RealData.py             # Real Raman data entry point
├── optimization.py             # Alternating updates and network fitting
├── func.py                     # Factor initialization, encodings, regularization
├── model/
│   ├── model_loader.py         # Spatial and spectral network construction
│   ├── LRNet.py                # Deep-prior network definitions
│   ├── common.py               # Shared network components
│   ├── basicblock.py           # Building blocks
│   └── utils.py                # Supporting utilities
├── test_PSRN_SSIM_SAM.m         # Common MATLAB evaluation procedure
├── Dataset/                    # Download separately
│   ├── PS_ball_data.mat
│   ├── CM_layer10.mat
│   ├── Cell_Layer10_mixed.mat
│   └── Simu_Celldata/
└── Results/
    ├── metric.py               # Python monitoring metrics; part of the source
    ├── PS_ball_data/           # Example reconstruction output directory
    ├── model_weights.pth       # Temporary weights shared across outer iterations
    └── Compared_method/        # Downloadable comparison implementations
```

`Dataset/`, reconstruction directories, temporary weights, and the listed comparison-method directories are excluded from Git. **Keep `Results/metric.py`: it is an imported source module.**

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YurongChen1998/FactSD_SE.git
cd FactSD_SE
```

Run the commands below from the repository root so that relative data paths and imports resolve correctly.

### 2. Create a Python environment

```bash
conda create -n factsd python=3.12 -y
conda activate factsd
```

### 3. Install PyTorch and dependencies

The current implementation requires an **NVIDIA GPU with a CUDA-enabled PyTorch installation**: the optimizer initializes CUDA when imported. Select a compatible build using the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/).

The following commands match the environment used for the small-scale execution check described below:

```bash
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==1.26.4 scipy==1.17.0 scikit-learn==1.7.2
python -m pip install matplotlib==3.9.2 Pillow==10.4.0 opencv-python==4.11.0.86 scikit-image==0.24.0
python -m pip install pytorch-msssim==1.0.0 thop==0.1.1.post2209072238
```

Verify GPU availability:

```bash
python -c "import torch; assert torch.cuda.is_available(), 'CUDA is required'; print(torch.__version__); print(torch.cuda.get_device_name(0))"
```

<details>
<summary><strong>Environment verification and its scope</strong></summary>

A small synthetic test was completed with Python 3.12.7, PyTorch 2.9.0, CUDA 12.8, and an NVIDIA GeForce RTX 5090 on Windows. It exercised two outer iterations, network fitting, weight reuse, and MAT-file saving on a $32\times32\times64$ cube. The reconstruction had the expected shape and finite values.

This is an execution check, not a full-dataset reproduction or a statement of the original paper's training environment. The listed GPU is the verification device, not a minimum hardware requirement. Memory demand depends on cube dimensions, rank, and network width.

</details>

MATLAB with Image Processing Toolbox (`psnr` and `ssim`) is needed only for the common final evaluation procedure.

## Data and downloads

Datasets, saved reconstructions, and comparison implementations are provided through the following links:

| Mirror | Download | Access code |
| :--- | :--- | :---: |
| **Google Drive** | [Dataset, results, and comparison methods](https://drive.google.com/drive/folders/1TB1eCKdf0Byrv6QTrwq53UFc4NRgkbhg?usp=sharing) | — |
| **Baidu Netdisk** | [Dataset, results, and comparison methods](https://pan.baidu.com/s/1iScw3HvDoAHXPQ2l8lGU9g?pwd=fact) | `fact` |

Place dataset files directly under `Dataset/`, following the structure above. Place downloaded reconstructions under `Results/` and comparison implementations under `Results/Compared_method/`.

### Data format

The supplied loader expects MAT files readable by `scipy.io.loadmat`, with arrays in **height × width × spectral bands** order. Inputs and references must have matching shapes and consistent intensity scaling.

| Dataset file | Cube shape | Available observations |
| :--- | :--- | :--- |
| `PS_ball_data.mat` | `256 × 256 × 1015` | Gaussian and Gaussian–Poisson conditions |
| `CM_layer10.mat` | `100 × 167 × 1380` | Gaussian and Gaussian–Poisson conditions |
| `Cell_Layer10_mixed.mat` | `100 × 167 × 1380` | Six provided mixed-noise conditions |

| MAT variable | Meaning |
| :--- | :--- |
| `HR_RHSI` | Reference cube used for monitoring and evaluation. |
| `Gaussian_Noisy_RHSI_20` | Provided Gaussian-noise observation for GN (0.2). |
| `Gaussian_Noisy_RHSI_30`, `Gaussian_Noisy_RHSI_40` | Provided Gaussian-noise observations for GN (0.3) and GN (0.4). |
| `Noisy_RHSI_20`, `Noisy_RHSI_30`, `Noisy_RHSI_40` | Corresponding Gaussian–Poisson observations. |
| `Noisy_RHSI_1` through `Noisy_RHSI_6` | Mixed-noise observations in `Cell_Layer10_mixed.mat`. |

The numerical suffix identifies the supplied noise condition. Use the provided observation when reproducing an experiment; generating fresh noise produces a different realization. The Gaussian and Gaussian–Poisson variables are distinct inputs.

Inspect the variables without loading the complete arrays:

```bash
python -c "import scipy.io as sio; print(sio.whosmat('Dataset/PS_ball_data.mat'))"
```

## Quick start

### PS data under GN (0.2)

1. Download `PS_ball_data.mat` and place it in `Dataset/`.
2. In the **Data Configuration** section of [`main_SimuData.py`](main_SimuData.py), set:

```python
dataset_dir = './Dataset/'
data_list = ['PS_ball_data']
noisy_type = 'Gaussian_Noisy_RHSI_20'
```

3. Run:

```bash
python main_SimuData.py
```

The PS GN (0.2) branch selects the following initial settings:

| Setting | Value |
| :--- | ---: |
| Factorization rank | `2` |
| Coupling parameter `rho` | `0.001` |
| Regularization weight `lambda_R` | `0.0001` |
| Outer iterations | `15` |
| Initial network-fitting budget | `800` updates |
| Initial refinement budget | `400` updates |
| Spatial feature width | `32` |
| Mixed-noise mode / row subsampling | `0` / `0` |

The checked-in script currently selects `Noisy_RHSI_40`; change `noisy_type` as shown above to run GN (0.2). Dataset and observation selection are currently made inside the script.

### Other supplied experiments

Change `data_list` and `noisy_type` in the same entry point:

| Experiment | `data_list` | Example `noisy_type` |
| :--- | :--- | :--- |
| PS, Gaussian noise | `['PS_ball_data']` | `'Gaussian_Noisy_RHSI_30'` |
| PS, Gaussian–Poisson noise | `['PS_ball_data']` | `'Noisy_RHSI_20'` |
| Cell data | `['CM_layer10']` | `'Gaussian_Noisy_RHSI_20'` |
| Mixed-noise cell data | `['Cell_Layer10_mixed']` | `'Noisy_RHSI_1'` |

Use a separate output directory for each noise condition or independent trial. The supplied entry point otherwise groups results by dataset name. For example, change its `results_dir` assignment to:

```python
results_dir = './Results/' + data_name + '/' + noisy_type + '/'
```

## Configuration reference

### Principal parameters

| Parameter | Role |
| :--- | :--- |
| `rank` | Number of spatial–spectral factors in the low-rank representation. |
| `rho` | Coupling strength in the alternating reconstruction updates. |
| `lambda_R` | Weight of the spatial--spectral regularizer during network fitting. |
| `iter_num` | Number of outer alternating iterations. |
| `LR_iter` | Network-fitting budget when no previous weights are loaded. |
| `R_iter` | Refinement budget after weights from an earlier stage are loaded. |
| `num_C` | Feature width of the spatial network. |
| `mixed` | Selects the mixed-noise fitting objective when set to `1`. |
| `ds` | Enables alternate-row subsampling and reconstruction when set to `1`; use `0` for full sampling. |

The dataset-specific branches in `main_SimuData.py` override several parser defaults. The table below lists the resulting initial PS settings:

| Observation | Rank | `rho` | `lambda_R` |
| :--- | ---: | ---: | ---: |
| `Gaussian_Noisy_RHSI_20` | 2 | 0.001 | 0.0001 |
| `Noisy_RHSI_20` | 2 | 0.01 | 0.0001 |
| `Gaussian_Noisy_RHSI_30` | 3 | 0.01 | 0.0001 |
| `Noisy_RHSI_30` | 3 | 0.01 | 0.0001 |
| `Gaussian_Noisy_RHSI_40` | 4 | 0.03 | 0.0003 |
| `Noisy_RHSI_40` | 3 | 0.03 | 0.0002 |

For `CM_layer10`, the initial rank is 10. The GN (0.2)/GN (0.3) branches use `rho=0.001` and `lambda_R=0.01`; GN (0.4) uses `rho=0.01` and `lambda_R=0.02`. Initial fitting and refinement budgets are 1800 and 600 updates. The corresponding Gaussian–Poisson branches use the same settings.

The `Cell_Layer10_mixed` branch uses rank 11, `rho=0.001`, `lambda_R=0.01`, 4400 initial updates, 1200 refinement updates, spatial width 64, and `mixed=1`.

<details>
<summary><strong>Network architecture and optimization schedules</strong></summary>

| Component | Setting |
| :--- | :--- |
| Spatial network | Three scales; configurable width `num_C`; 16 skip channels. |
| Spectral network | Two scales; feature width 32; 16 skip channels. |
| Spatial positional encoding | Four frequency levels, producing 16 encoding channels. |
| Spectral positional encoding | Six frequency levels, producing 12 encoding channels. |
| Optimizer | AdamW, learning rate `1e-3`. |
| Input-perturbation standard deviation | `1/30`. |
| Standard fitting objective | Squared-error fitting term, scaled by 100. |
| Mixed-noise fitting objective | Weighted absolute-error and squared-error terms, with weights 5 and 0.1. |
| Regularization schedule | `lambda_R` is multiplied by `0.99` before each fitting stage. |
| Coupling schedule | `rho` is multiplied by `1.2` after each outer iteration. |
| Refinement schedule | After weight reuse, the next refinement budget is multiplied by `0.98` and rounded down. |
| Residual safeguard | Enabled by default, with geometric factor `0.999`. |

The residual safeguard limits the network update relative to the current outer iterate. Its threshold is initialized from the first update residual and decreases geometrically. The values in the main parameter tables are initial settings, before these schedules are applied.

</details>

## Programmatic use

The optimizer can also be called directly. This allows explicit numeric parameters, seeds, and output directories without relying on the entry-point parser.

Save the following as a Python script in the repository root, then run it from that directory:

```python
from pathlib import Path
from types import SimpleNamespace

import scipy.io as sio
import torch

from optimization import ADMM_Iter

device = torch.device('cuda:0')
data = sio.loadmat(
    'Dataset/PS_ball_data.mat',
    variable_names=['HR_RHSI', 'Gaussian_Noisy_RHSI_20'],
)
reference = torch.from_numpy(data['HR_RHSI']).to(device)
observation = torch.from_numpy(data['Gaussian_Noisy_RHSI_20']).to(device)

args = SimpleNamespace(
    rank=2,
    rho=0.001,
    lambda_R=1e-4,
    iter_num=15,
    LR_iter=800,
    R_iter=400,
    num_C=32,
    mixed=0,
    ds=0,
    seed=0,
    reset_model_weights=True,
    residual_safeguard=True,
    safeguard_q=0.999,
)

output_dir = Path('Results/PS_GN02_seed0')
output_dir.mkdir(parents=True, exist_ok=True)

reconstruction = ADMM_Iter(
    observation,
    reference,
    args,
    index='PS_GN02',
    save_path=output_dir.as_posix() + '/',
)

# Save the returned final outer iterate explicitly.
sio.savemat(
    output_dir / 'final_reconstruction.mat',
    {'x_rec': reconstruction.detach().cpu().numpy()},
)
```

`seed=0` is an explicit example setting, not a claim about the seed used for the published results. The optimizer uses `Results/model_weights.pth` as shared temporary state. Set `reset_model_weights=True` to start a fresh trial, and use separate working directories for concurrent runs.

## Real Raman data

[`main_RealData.py`](main_RealData.py) contains the real-data example for `PS_ball_S1`. Configure `dataset_dir`, `data_list`, and `noisy_type` to match your downloaded files.

**Compatibility edit for the current entry point:** it declares `lambda_`, while the shared optimizer expects `rho`. Replace that parser declaration with:

```python
parser.add_argument('--rho', type=float, default=0.03,
                    help='Coupling strength in the reconstruction updates')
```

Then run:

```bash
python main_RealData.py
```

The supplied `PS_ball_S1` example divides the reference and observation by 81 and 15, respectively. These are dataset-specific acquisition scaling factors. For a different dataset, use the scaling appropriate to its measurements and ensure that the observation and reference are comparable. The current real-data entry point still expects `HR_RHSI` for its evaluation calls.

## Outputs

During optimization, reconstructions are saved when the fitting loss improves. A typical saved filename has the form:

```text
Results/<dataset>/K<outer_index>_<PSNR>_<SAM>.mat
```

| Item | Meaning |
| :--- | :--- |
| `K<outer_index>` | Zero-based outer iteration index. |
| `PSNR`, `SAM` in the filename | Python monitoring metrics at the saved iteration. |
| `x_rec` | Reconstruction array in `H × W × B` order. |
| `Results/model_weights.pth` | Intermediate spatial and spectral network weights. |

The supplied main scripts remove the temporary weights after a dataset finishes normally. An interrupted run may leave the weights available for reuse. The direct optimizer call returns the final outer iterate; it can be saved separately, as in the programmatic example.

## Evaluation

Use [`test_PSRN_SSIM_SAM.m`](test_PSRN_SSIM_SAM.m) for the common final PSNR, SSIM, and SAM evaluation.

1. Each reference spectrum and reconstructed spectrum is independently min--max normalized.
2. PSNR and SSIM are computed for each spectral band and averaged over bands.
3. SAM is computed for each spatial pixel and averaged over pixels, in **radians**.

From MATLAB, with the repository root as the current directory:

```matlab
reference = load('Dataset/PS_ball_data.mat', 'HR_RHSI');
[name, folder] = uigetfile('Results/PS_ball_data/*.mat', ...
                         'Select a FactSD reconstruction');
assert(~isequal(name, 0), 'No reconstruction selected.');
result = load(fullfile(folder, name), 'x_rec');

HR_RHSI = reference.HR_RHSI;
R_hsi = result.x_rec;
run('test_PSRN_SSIM_SAM.m');

fprintf('PSNR: %.6f dB\n', mean(psnr_all));
fprintf('SSIM: %.6f\n', mean(ssim_all));
fprintf('SAM:  %.6f rad\n', mean(SAM_all));
```

Keep the evaluation script's `a=0` setting for single-result evaluation. Its alternate branch renames result files.

> **Monitoring and final evaluation serve different purposes.** The Python monitoring functions and MATLAB evaluation use different PSNR/SSIM implementations. Recompute final comparison values with the common MATLAB procedure instead of copying metrics from filenames. Ensure MATLAB resolves its intended `psnr` and `ssim` functions if third-party toolbox directories are on the search path.

## Comparison methods

The downloadable comparison package includes the following methods:

| Category | Methods |
| :--- | :--- |
| Matrix, tensor, and collaborative filtering | SVD, BM3D, BM4D, TDL, LRTV, LRTDTV, FastHyDe, GLF, NGMeet |
| Deep-prior and learned methods | DHP, DS2DP, DeepTensor, DSDP, Flex-DLD, RCILD |

The implementations are organized under `Results/Compared_method/`. The classical-method collection retains the directory name `Optimizatino_based_compared_methods` used in the supplied package. The other directories use their method names.

The package is distributed separately from the core FactSD repository. Each method has its own dependencies, data paths, and experiment settings. Consult its accompanying documentation and retain its original author and license notices. Use the same reference, noisy observation, and final evaluation procedure for a given comparison.

## Reproducibility

For each experiment, record the dataset file, observation key, parameter settings, random seed, software versions, device, and output-selection rule.

The main scripts set the NumPy seed to 1234. To also control the PyTorch initialization used by the optimizer, supply `args.seed` through the programmatic interface. Start independent trials with fresh temporary weights and keep the observation fixed when measuring variability due to algorithmic initialization. A fixed seed alone does not establish identical results across different software and hardware environments.

The saved Python filenames are not a complete experiment record. In particular, they do not encode the noise variable, all parameter values, or the random seed.

## Troubleshooting

<details>
<summary><strong>CUDA is unavailable or importing the optimizer fails</strong></summary>

Check `torch.cuda.is_available()` and confirm that your installed PyTorch build supports your NVIDIA driver and GPU. The current source initializes CUDA at import time, so its device-selection expression does not provide a complete CPU execution path.

</details>

<details>
<summary><strong>A dataset, observation key, or output directory is missing</strong></summary>

Run from the repository root, verify `dataset_dir`, and inspect the MAT variable names with `scipy.io.whosmat`. Ensure the dataset directory does not contain an extra nested `Dataset/` folder after extraction. `Gaussian_Noisy_RHSI_20` and `Noisy_RHSI_20` are different keys.

Create the output directory before using the programmatic interface. Preserve `Results/metric.py`, which is required by the optimizer.

</details>

<details>
<summary><strong>Numeric command-line overrides fail or appear to be ignored</strong></summary>

The current parser declarations do not specify numeric types for most arguments. Explicit command-line overrides can therefore be parsed as strings, while dataset-specific branches also overwrite several settings. Use the documented in-script configuration or the programmatic interface. If extending the parser, declare the appropriate `type=int` or `type=float` and account for the dataset-specific overrides.

</details>

<details>
<summary><strong>A checkpoint has incompatible tensor shapes</strong></summary>

A previous run may have left `Results/model_weights.pth` with a different rank or network width. Start a fresh run with `args.reset_model_weights=True` through the programmatic interface. Avoid concurrent runs that share the same working directory and temporary-weight path.

</details>

<details>
<summary><strong>MATLAB v7.3 data cannot be read by the supplied loader</strong></summary>

The entry scripts use `scipy.io.loadmat`. Supply a compatible non-HDF5 MAT file, or adapt the loader for HDF5-based v7.3 data while preserving the expected `H × W × B` array order.

</details>

## Citation

Publication details will be added when available. Until then, the software repository can be referenced as:

```bibtex
@misc{factsd_code,
  title        = {{FactSD}},
  howpublished = {\url{https://github.com/YurongChen1998/FactSD_SE}},
  note         = {Research code for Raman hyperspectral image denoising}
}
```

<!-- Maintainer: replace the repository reference with the confirmed paper
     title, full author list, venue/year, and DOI or arXiv link when available. -->

## License and acknowledgements

A project-level license has not yet been specified in this repository. The release license will be stated in a dedicated `LICENSE` file. Third-party comparison implementations and reused components have their own license notices.

We thank the authors of the deep-prior architectures, hyperspectral denoising baselines, and scientific software used in this project.

## Contact

**Yurong Chen** · Hunan University  
Email: [chenyurong1998@outlook.com](mailto:chenyurong1998@outlook.com)

For reproducible bug reports, please [open an issue](https://github.com/YurongChen1998/FactSD_SE/issues) and include the command or configuration, dataset and observation key, software versions, GPU model, and complete error message.

---

<div align="center">

**FactSD · Raman hyperspectral image denoising**

[Back to top](#factsd)

</div>
