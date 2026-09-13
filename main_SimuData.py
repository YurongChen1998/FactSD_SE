##############################################################################
####                             Yurong Chen                              ####
####                      chenyurong1998 AT outlook.com                   ####
####                           Hunan University                           ####
####                       Happy Coding Happy Ending                      ####
##############################################################################

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent

#-----------------------Opti. Configuration -----------------------#
parser = argparse.ArgumentParser(description="FactSD experiments", allow_abbrev=False)
parser.add_argument('--iter_num',    default = 15,     type = int,                     help = "PnP iterations")
parser.add_argument('--rho',         default = 0.01,   type = float,                   help = "Initial PnP coupling")
parser.add_argument('--LR_iter',     default = 800,    type = int,                     help = "Initial network-fitting epochs")
parser.add_argument('--R_iter',      default = 400,    type = int,                     help = "Initial refinement epochs")
parser.add_argument('--lambda_R',    default = 0.0001, type = float,                   help = "TV regularization weight")
parser.add_argument('--num_C',       default = 32,     type = int,                     help = "Spatial feature width")
parser.add_argument('--rank',        default = 2,      type = int,                     help = "Factorization rank")
parser.add_argument('--mixed',       default = 0,      type = int,   choices = (0, 1), help = "Mixed-noise mode")
parser.add_argument('--ds',          default = 0,      type = int,   choices = (0, 1), help = "Row subsampling mode")
parser.add_argument('--safeguard_q', default = 0.99,   type = float,                   help = "Safeguard decay factor")
parser.add_argument('--seed',        default = 1234,   type = int,                     help = "NumPy / PyTorch random seed")
parser.set_defaults(
    data_name='PS_ball_data', noisy_type='Noisy_RHSI_20',
    reset_model_weights=True, deterministic=True, residual_safeguard=True,
    save_intermediate=True, align_factors=True,
    spectral_encoding_levels=6, checkpoint_before_step=False,
)
# Optional command-line selection; numeric values explicitly supplied here take priority.
parser.add_argument('--case',                                                          help = "YAML preset, e.g. Cell_Layer10_mixed__C2")
parser.add_argument('--config',                        type = Path,                    help = "Explicitly use a YAML configuration file")
parser.add_argument('--data-dir',                      type = Path,                    help = "Override dataset_dir")
parser.add_argument('--output-dir',                    type = Path,                    help = "Output directory")

# ------------------------ Data Configuration ----------------------- #
dataset_dir = './Dataset/'
data_list = ['PS_ball_data']
noisy_type = 'Noisy_RHSI_20'


def run_case(data_name, input_key, settings, data_dir, output, case_id=None, config_path=None):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import numpy as np
    import scipy.io as sio
    import torch
    from func import configure_determinism
    from optimization import ADMM_Iter

    torch.set_num_threads(8)
    configure_determinism(settings["deterministic"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ------------------------ Load data ------------------------ #
    data_path = (data_dir / data_name).with_suffix(".mat").resolve()
    data = sio.loadmat(data_path, variable_names=[input_key, "HR_RHSI"])
    noisy, reference = data[input_key], data.get("HR_RHSI")
    del data
    args = SimpleNamespace(**settings)
    case_id = case_id or f"{data_name}__{input_key}"
    output.mkdir(parents=True, exist_ok=True)
    print("Case:", case_id, "seed:", args.seed, "q:", args.safeguard_q, flush=True)
    print("Output:", output, flush=True)
    if reference is None:
        print("HR_RHSI is absent; reporting fitting loss without reference metrics.")

    # ----------------------- Optimization ---------------------- #
    previous_directory = Path.cwd()
    with TemporaryDirectory(prefix="factsd_") as temporary:
        (Path(temporary) / "Results").mkdir()
        try:
            os.chdir(temporary)
            result = ADMM_Iter(
                torch.from_numpy(noisy).to(device),
                torch.from_numpy(reference).to(device) if reference is not None else None,
                args, index=data_name, save_path=str(output),
            )
        finally:
            os.chdir(previous_directory)
    saved_iterations = range(1, args.iter_num + 1) if settings.get("save_intermediate", True) else (args.iter_num,)
    for path in output.glob("K*.mat"):
        iteration = path.stem.split("_", 1)[0][1:]
        if iteration.isdigit() and int(iteration) not in saved_iterations:
            path.unlink()
    final_path = next(output.glob(f"K{args.iter_num}_*.mat"), output / f"K{args.iter_num}.mat")
    print("Saved:", final_path, flush=True)
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    from func import load_experiments

    for experiment in load_experiments(args, data_list, noisy_type, dataset_dir, argv):
        run_case(**experiment)


if __name__ == "__main__":
    main()
