<div align="center">

# FactSD

### Adaptive Factorization of Spectral Differences for Raman Hyperspectral Image Restoration

**Adaptive factorization · Spectral differences · Untrained R1DNet**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](#installation)
[![CUDA](https://img.shields.io/badge/CUDA-GPU_acceleration-76B900?style=flat-square&logo=nvidia&logoColor=white)](#installation)
[![Data](https://img.shields.io/badge/Data-Download-00897B?style=flat-square)](#data-and-downloads)

[🔬 Overview](#overview) · [🛠️ Installation](#installation) · [📦 Data](#data-and-downloads) · [🚀 Quick Start](#quick-start) · [📊 Evaluation](#evaluation) · [📖 Citation](#citation)

</div>

---

<a id="overview"></a>

## 🔬 Overview

Raman hyperspectral imaging captures rich spatial and spectral information for chemical imaging and biomedical analysis. However, weak spontaneous Raman scattering makes high-resolution, full-spectrum acquisition with a high signal-to-noise ratio time-consuming. Restoration from noisy or spatially under-sampled measurements can help reduce this acquisition burden, but conventional hyperspectral restoration methods often overlook the peak-dominant spectra and strong inter-band correlations of Raman data.

**FactSD** addresses these characteristics through learnable matrix factorization of spectral differences. Here, a spectral difference is the residual between an individual spectral-band image and the mean image across all spectral bands. The proposed **Rank-One-Down untrained neural networks (R1DNet)** learn compact spatial and spectral factors of these differences. Their product reconstructs the spectral differences, and adding back the mean spectral image recovers the Raman cube. The networks are optimized for each observation without external training data.

Within a plug-and-play (PnP) optimization framework, this learned representation is combined with measurement consistency and spatial-spectral regularization. Experiments reported in the accompanying study demonstrate high-fidelity, stable restoration with substantially reduced computational cost.

### 🔄 Workflow

```text
Noisy Raman cube
    ↓
Initialize reconstruction, sparse component and dual variable
    ↓
Repeat for each PnP iteration:
    1. Update data consistency and the sparse component
    2. Form spectral differences by subtracting the mean band image
    3. Initialize low-rank factors; align them if enabled
    4. Fit R1DNet, reusing weights after the first iteration
    5. Multiply learned factors and restore the mean image
    6. Apply the residual safeguard and update the dual variable
    7. Evaluate against the reference if available; save only the final iteration
    ↓
Return the final PnP reconstruction
```

For row subsampling (`ds=1`), the optimizer subsamples the supplied cube and interpolates missing rows during reconstruction. Within each network-fitting stage, the output with the lowest data-fitting loss is retained. The returned PnP result is the final iteration, rather than an iteration selected using reference PSNR.

<a id="repository-structure"></a>

## 📁 Repository structure

```text
FactSD_SE/
├── main_SimuData.py        # Simulated-data main() and run_case()
├── main_RealData.py        # Real-data main() and run_case()
├── config.yaml             # Dataset and observation presets for simulated data
├── optimization.py         # PnP updates, network fitting and MAT saving
├── func.py                 # Configuration loading, initialization and utilities
├── model/                  # Spatial and spectral network definitions
├── test_PSRN_SSIM_SAM.m    # Common MATLAB evaluation procedure
├── Dataset/                # Download separately
└── Results/
    ├── metric.py           # Python evaluation functions; keep this source file
    ├── PS_ball_data/       # Simulated PS reconstructions
    ├── CM_layer10/         # Simulated CM reconstructions
    ├── Cell_Layer10_mixed/ # Simulated Cell reconstructions
    ├── PS_ball_S1/         # Real PS reconstructions
    └── Compared_method/    # Downloadable comparison implementations
```

`Dataset/`, the listed reconstruction directories and comparison implementations are excluded from Git. **Keep `Results/metric.py`: it is imported by the optimizer.** Configuration-loading functions are part of `func.py`; there is no separate configuration-loader module.

<a id="installation"></a>

## 🛠️ Installation

### 1. 📥 Clone the repository

```bash
git clone https://github.com/YurongChen1998/FactSD_SE.git
cd FactSD_SE
```

Run the examples below from the repository root. The entry scripts resolve their default dataset and output directories relative to that root.

### 2. 🐍 Create a Python environment

```bash
conda create -n factsd python=3.12 -y
conda activate factsd
```

### 3. ⚙️ Install PyTorch and dependencies

The entry scripts select `cuda:0` when CUDA is available and otherwise use the CPU. Full Raman cubes can be computationally demanding; the installation example below uses a CUDA-enabled PyTorch build.

Example environment:

```bash
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==1.26.4 scipy==1.17.0 scikit-learn==1.7.2 PyYAML==6.0.1
python -m pip install matplotlib==3.9.2 Pillow==10.4.0 opencv-python==4.11.0.86 scikit-image==0.24.0
python -m pip install pytorch-msssim==1.0.0
```

Check the selected device:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

MATLAB with Image Processing Toolbox (`psnr` and `ssim`) is needed only for the common final evaluation procedure.

<a id="data-and-downloads"></a>

## 📦 Data and downloads

Download the datasets and comparison-method implementations from any of the mirrors below:

| Mirror | Dataset | Comparison code | Access code |
| :--- | :--- | :--- | :---: |
| ☁️ **Google Drive** | [Dataset.zip](https://drive.google.com/file/d/1Qpukr-F9zZ8otT5LN8dVnS5deSKjIB63/view?usp=sharing) | [Compared_method.zip](https://drive.google.com/file/d/1NbhppaJGc-4kT4JcCxwEkUzy6ofc4AWF/view?usp=sharing) | — |
| 📥 **Baidu Netdisk** | [Dataset.zip](https://pan.baidu.com/s/1Nu40_PSUeeyh1kLU0CwEAw?pwd=fact) | [Compared_method.zip](https://pan.baidu.com/s/1sgES1FVCVBZusIAUeAACAQ?pwd=fact) | `fact` |

Place dataset files under `Dataset/`, following the structure above, and comparison implementations under `Results/Compared_method/`.

### 🗂️ Data format

The supplied loader expects MAT files readable by `scipy.io.loadmat`, with arrays in **height × width × spectral bands** order. Inputs and references must have matching shapes and consistent intensity scaling.

| Dataset file | Cube shape | Available observations |
| :--- | :--- | :--- |
| `PS_ball_data.mat` | `256 × 256 × 1015` | Gaussian and Gaussian–Poisson conditions |
| `CM_layer10.mat` | `100 × 167 × 1380` | Gaussian and Gaussian–Poisson conditions |
| `Cell_Layer10_mixed.mat` | `100 × 167 × 1380` | Six provided mixed-noise conditions |

| MAT variable | Meaning |
| :--- | :--- |
| `HR_RHSI` | Reference cube used for monitoring and evaluation. |
| `Gaussian_Noisy_RHSI_20`, `Gaussian_Noisy_RHSI_30`, `Gaussian_Noisy_RHSI_40` | Gaussian observations at levels 0.2, 0.3 and 0.4; CM also includes `Gaussian_Noisy_RHSI_10`. |
| `Noisy_RHSI_20`, `Noisy_RHSI_30`, `Noisy_RHSI_40` | Corresponding Gaussian–Poisson observations; CM also includes `Noisy_RHSI_10`. |
| `Noisy_RHSI_1` through `Noisy_RHSI_6` | Mixed-noise observations in `Cell_Layer10_mixed.mat`. |

Inspect the variables without loading the complete arrays:

```bash
python -c "import scipy.io as sio; print(sio.whosmat('Dataset/PS_ball_data.mat'))"
```

<a id="quick-start"></a>

## 🚀 Quick start

### ▶️ Run the default PS experiment

Place `PS_ball_data.mat` in `Dataset/`, then run:

```bash
python main_SimuData.py
```

This selects `PS_ball_data.mat` → `Noisy_RHSI_20` using the defaults in the main script:

| Parameter | Default | Role |
| :--- | ---: | :--- |
| `iter_num` | `15` | PnP iterations |
| `rank` | `2` | Factorization rank |
| `rho` | `0.01` | Initial PnP coupling |
| `lambda_R` | `0.0001` | Initial TV regularization weight |
| `LR_iter` | `800` | Initial network-fitting epoch count |
| `R_iter` | `400` | Initial refinement epoch count |
| `num_C` | `32` | Spatial feature width |
| `safeguard_q` | `0.99` | Residual-bound decay factor |
| `seed` | `1234` | NumPy and PyTorch random seed |
| `mixed` / `ds` | `0` / `0` | Mixed-noise fitting / row subsampling |

The default simulated experiment also enables deterministic operations, factor alignment and fresh weights. Only the final reconstruction is saved (`save_intermediate=False`). Spectral encoding uses six levels. `rho`, `lambda_R` and refinement epoch counts evolve inside the optimizer; the table lists their initial values.

### 🎯 Select an observation or YAML preset

Edit the **Data Configuration** section for IDE-based runs:

```python
dataset_dir = './Dataset/'
data_list = ['PS_ball_data']
noisy_type = 'Gaussian_Noisy_RHSI_20'
```

Alternatively, select a named preset from the command line:

```bash
python main_SimuData.py --case PS_ball_data__G2
python main_SimuData.py --case CM_layer10__G2
python main_SimuData.py --case Cell_Layer10_mixed__C2
```

`config.yaml` contains 20 observation presets:

| Dataset | Case IDs | MAT inputs |
| :--- | :--- | :--- |
| `PS_ball_data` | `N2`–`N4`, `G2`–`G4` | `Noisy_RHSI_20/30/40`, `Gaussian_Noisy_RHSI_20/30/40` |
| `CM_layer10` | `N1`–`N4`, `G1`–`G4` | `Noisy_RHSI_10/20/30/40`, `Gaussian_Noisy_RHSI_10/20/30/40` |
| `Cell_Layer10_mixed` | `C1`–`C6` | `Noisy_RHSI_1` through `Noisy_RHSI_6` |

For PS GN (0.2), `PS_ball_data__G2` uses rank 2, `rho=0.001`, `lambda_R=0.0001`, 12 PnP iterations, 2400 initial fitting epochs, 400 initial refinement epochs, and `q=0.999`.

Parameter selection follows these rules:

```text
Scene matches args.data_name / args.noisy_type → use main-script defaults
Scene differs, or --case / --config is given  → load YAML parameters
Explicit numeric command-line arguments      → override the selected parameters
```

The scene identifiers in `parser.set_defaults()` describe which observation the main-script defaults belong to. Within YAML, a case overrides its dataset's `parameters`; any shared top-level `defaults` are applied first. Configuration loading is handled by `load_experiments()` in `func.py`.

**The default PS N2 run uses 15 PnP iterations, while `--case PS_ball_data__N2` loads the YAML preset with 12.** To use that preset with 15 iterations, specify the override explicitly:

```bash
python main_SimuData.py --case PS_ball_data__N2 --iter_num 15 --safeguard_q 0.99
python main_SimuData.py --case CM_layer10__G2 --data-dir ./Dataset --output-dir ./Results/CM_layer10/G2_run1
python main_SimuData.py --config ./config.yaml
python main_SimuData.py --help
```

Numeric parser options can be overridden on the command line. Additional options such as `align_factors`, `spectral_noise_std` and `svd_power_iterations` are set in the relevant YAML preset or in the main-script defaults; they are not separate CLI flags.

The simulated loader accepts an absent `HR_RHSI`. If supplied, the reference is used for monitoring and filenames, not in the fitting loss or to select the returned PnP iteration. The noise suffix chooses an existing MAT variable; the entry point does not generate a new noisy observation.

<a id="programmatic-use"></a>

## 💻 Programmatic use

Both entry scripts provide `main(argv=None)` and `run_case(...)`. Importing either entry script does not start an experiment. Use `main()` to run the same parameter and output handling as the command-line interface:

```python
from main_SimuData import main

main([
    "--case", "PS_ball_data__G2",
    "--iter_num", "12",
    "--output-dir", "./Results/PS_ball_data/G2_custom",
])
```

`run_case()` returns the final reconstruction tensor for a single experiment. For simulated data it accepts a `settings` dictionary; for real data it accepts the parsed `args` object. Both isolate the working directory during optimization and restore it afterward. Best network weights are copied into memory and reused across PnP iterations without checkpoint file reads or writes during a normal run.

The optimizer broadcasts the mean band image instead of copying it across every band. Evaluation caches the normalized reference, normalizes each reconstruction once for PSNR/SSIM/SAM, and computes SAM in vectorized chunks. Metric definitions and existing zero-spectrum behavior are retained; SAM can differ by floating-point roundoff. Network initialization order, optimizer resets, and `checkpoint_before_step` settings are preserved to keep the reconstruction's random-number sequence unchanged.

Run the lightweight regression tests with:

```bash
python -B -m unittest discover -s tests -v
```

<a id="real-raman-data"></a>

## 🧪 Real Raman data

[`main_RealData.py`](main_RealData.py) uses the same `main()` / `run_case()` structure as the simulated entry. **It uses `args` directly and does not load YAML or apply scene-dependent parameter overrides.** Edit its parser defaults or pass numeric command-line values.

The supplied data selection is:

```python
dataset_dir = './Dataset/'
data_list = ['PS_ball_S1']
noisy_type = 'Noisy_RHSI'
```

```bash
python main_RealData.py
python main_RealData.py --rank 3 --rho 0.03 --lambda_R 0.01 --output-dir ./Results/PS_ball_S1/run1
python main_RealData.py --help
```

| Setting | Default |
| :--- | ---: |
| PnP iterations | `20` |
| Rank / spatial feature width | `3` / `32` |
| Initial `rho` / `lambda_R` | `0.03` / `0.01` |
| Initial network-fitting epoch count | `1800` |
| Initial refinement epoch count | `400` |
| Safeguard q | `0.99` |
| Mixed-noise mode / row subsampling | `0` / `0` |

The loader expects both `Noisy_RHSI` and `HR_RHSI`. For `PS_ball_S1`, it divides the reference by 81 and the observation by 15. For other dataset names, the current code uses divisors of 552 and 53, respectively. These acquisition-specific factors should be adapted when using another dataset.

The real-data entry sets the NumPy seed to 1234. It does not currently set a PyTorch seed or enable the simulated entry's deterministic and factor-alignment options. Results are saved under `Results/<dataset>/` by default.

<a id="outputs"></a>

## 💾 Outputs

Both entry scripts and all YAML presets default to `save_intermediate=False`: only the final PnP reconstruction is written to the observation directory.

```text
Results/<dataset>/<noisy_variable>/
└── K<iter_num>_PSNR_<value>_SSIM_<value>_SAM_<value>.mat
```

| Item | Meaning |
| :--- | :--- |
| `K<n>_PSNR_..._SSIM_..._SAM_....mat` | Reconstruction after PnP iteration `n`, starting from 1; metrics from the Python evaluator are shown to three decimal places. |
| `K<iter_num>_PSNR_..._SSIM_..._SAM_....mat` | Final PnP reconstruction. |
| `x_rec` | Reconstruction array in `H × W × B` order, stored in every MAT file. |

Both entry scripts use a temporary working directory for run isolation and remove it when the run exits. Network checkpoints remain in memory; only reconstruction MAT files are written to the chosen result directory. Simulated outputs use `Results/<dataset>/<noisy_variable>/`; real-data outputs use `Results/<dataset>/`. `--output-dir` overrides these defaults; when running several datasets, each receives its own subdirectory.

Without a reference in simulated runs, the final filename is `K<iter_num>.mat`. After the final MAT write succeeds, both entry scripts remove previous `K<n>.mat` and `K<n>_PSNR_..._SSIM_..._SAM_....mat` iteration outputs from that output directory, leaving only the new final result. Other filenames are retained. Earlier results are not pruned if the final write fails. Use a separate output directory to retain a previous experiment.

The returned reconstruction is the final PnP iteration. Per-iteration console metrics are still computed; only intermediate MAT writes are skipped. For debugging, explicitly set `save_intermediate=True` in the selected YAML preset or programmatic settings to retain every iteration again.

<a id="evaluation"></a>

## 📊 Evaluation

Use [`test_PSRN_SSIM_SAM.m`](test_PSRN_SSIM_SAM.m) for the common final PSNR, SSIM, and SAM evaluation.

1. Each reference spectrum and reconstructed spectrum is independently min--max normalized.
2. PSNR and SSIM are computed for each spectral band and averaged over bands.
3. SAM is computed for each spatial pixel and averaged over pixels, in **radians**.

The current MATLAB script loads its reference and reconstruction at the top of the file. **Replace its initial loading block**, up to but excluding `img1 = double(HR_RHSI); img2 = double(R_hsi);`, with a selection such as:

```matlab
clc;
reference = load('Dataset/PS_ball_data.mat', 'HR_RHSI');
[name, folder] = uigetfile('Results/PS_ball_data/Noisy_RHSI_20/*.mat', ...
                         'Select a FactSD reconstruction');
assert(~isequal(name, 0), 'No reconstruction selected.');
result = load(fullfile(folder, name), 'x_rec');
HR_RHSI = reference.HR_RHSI;
R_hsi = result.x_rec;
```

Keep the metric calculation below that block unchanged, then run `test_PSRN_SSIM_SAM.m` from the repository root. It reports `mean(psnr_all)`, `mean(ssim_all)` and `mean(SAM_all)`. Change the reference path and selection folder for CM or Cell data.

The script's supplied loading block currently searches for `K11*.mat` directly under `Results/PS_ball_data/`; update it for the actual observation subdirectory. Merely loading a result before calling `run(...)` will not change that selection, because the script reloads its own inputs. The current script evaluates one selected reconstruction and does not batch-rename files.

> **Monitoring and final evaluation serve different purposes.** The Python monitoring functions and MATLAB evaluation use different PSNR/SSIM implementations. Recompute final comparison values with the common MATLAB procedure instead of copying metrics from filenames. Ensure MATLAB resolves its intended `psnr` and `ssim` functions if third-party toolbox directories are on the search path.

<a id="comparison-methods"></a>

## 🧩 Comparison methods

Download the comparison package from the [mirrors above](#data-and-downloads). It includes the following methods:

| Category | Methods |
| :--- | :--- |
| Matrix, tensor, and collaborative filtering | SVD, BM3D, BM4D, TDL, LRTV, LRTDTV, FastHyDe, GLF, NGMeet |
| Deep-prior and learned methods | DHP, DS2DP, DeepTensor, DSDP, Flex-DLD, RCILD |

The implementations are organized under `Results/Compared_method/`. The classical-method collection retains the directory name `Optimizatino_based_compared_methods` used in the supplied package. The other directories use their method names.

The package is distributed separately from the core FactSD repository. Each method has its own dependencies, data paths, and experiment settings. Consult its accompanying documentation and retain its original author and license notices. Use the same reference, noisy observation, and final evaluation procedure for a given comparison.

<a id="troubleshooting"></a>

## 🔧 Troubleshooting

<details>
<summary><strong>🖥️ CUDA is unavailable or importing the optimizer fails</strong></summary>

Check `torch.cuda.is_available()` and confirm that your installed PyTorch build supports your NVIDIA driver and GPU. The reported full-data experiments were run on an NVIDIA GPU; the entry-point merge was checked with short CPU fixtures as well.

</details>

<details>
<summary><strong>📂 A dataset, observation key, or output directory is missing</strong></summary>

Verify `dataset_dir` in the selected main script, and inspect the MAT variable names with `scipy.io.whosmat`. Ensure the dataset directory does not contain an extra nested `Dataset/` folder after extraction. `Gaussian_Noisy_RHSI_20` and `Noisy_RHSI_20` are different keys.

Both entry scripts create their output directories. Preserve `Results/metric.py`, which is required by the optimizer.

</details>

<details>
<summary><strong>⚙️ Numeric command-line overrides fail or appear to be ignored</strong></summary>

`main_SimuData.py` defines the typed command-line arguments and default parameters. `load_experiments()` in `func.py` preserves defaults for the matching scene and loads YAML for other scenes. Explicit numeric command-line values take priority in both cases. Check the main-script defaults or the selected YAML preset. Without `--case`, edit `data_list` and `noisy_type` in the main script to select the input.

</details>

<details>
<summary><strong>🔄 A checkpoint has incompatible tensor shapes</strong></summary>

Both entry scripts isolate each run in a temporary working directory. A direct call to `ADMM_Iter()` can load an existing `Results/model_weights.pth` once when `reset_model_weights=False`; later checkpoints stay in memory and are not exported to that file. Set `reset_model_weights=True` to remove an old file and start fresh. Direct calls to `Low_Rank_Decomposition_PnP()` without a `checkpoint_state` dictionary retain file output, writing the best checkpoint once at the end of fitting; create `Results/` first. Use separate processes and working directories for concurrent entry-script experiments.

</details>

<details>
<summary><strong>🗃️ MATLAB v7.3 data cannot be read by the supplied loader</strong></summary>

The entry scripts use `scipy.io.loadmat`. Supply a compatible non-HDF5 MAT file, or adapt the loader for HDF5-based v7.3 data while preserving the expected `H × W × B` array order.

</details>

<a id="citation"></a>

## 📖 Citation

Yurong Chen, Yaonan Wang, Xingjian Liu, Ming-Ming Cheng, and Hui Zhang. “Adaptive Factorization of Spectral Differences for Raman Hyperspectral Image Restoration.” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, early access, 2026. [DOI: 10.1109/TPAMI.2026.3758089](https://doi.org/10.1109/TPAMI.2026.3758089)

```bibtex
@article{chen2026factsd,
  author  = {Chen, Yurong and Wang, Yaonan and Liu, Xingjian and Cheng, Ming-Ming and Zhang, Hui},
  title   = {Adaptive Factorization of Spectral Differences for {Raman} Hyperspectral Image Restoration},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year    = {2026},
  pages   = {1--18},
  doi     = {10.1109/TPAMI.2026.3758089}
}
```

<a id="contact"></a>

## 📬 Contact

**Yurong Chen** · Hunan University  
✉️ Email: [chenyurong1998@outlook.com](mailto:chenyurong1998@outlook.com)

For reproducible bug reports, please [open an issue](https://github.com/YurongChen1998/FactSD_SE/issues) and include the command or configuration, dataset and observation key, software versions, GPU model, and complete error message.

---

<div align="center">

**FactSD · Raman hyperspectral image restoration**

[⬆️ Back to top](#factsd)

</div>
