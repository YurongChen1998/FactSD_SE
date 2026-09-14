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
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent

#-----------------------Opti. Configuration -----------------------#
parser = argparse.ArgumentParser(description="FactSD real-data experiments", allow_abbrev=False)
parser.add_argument('--iter_num',    default = 20,     type = int,                     help = "PnP iterations")
parser.add_argument('--rho',         default = 0.03,   type = float,                   help = "Initial PnP coupling")
parser.add_argument('--LR_iter',     default = 1800,   type = int,                     help = "Initial network-fitting epochs")
parser.add_argument('--R_iter',      default = 400,    type = int,                     help = "Initial refinement epochs")
parser.add_argument('--lambda_R',    default = 0.01,   type = float,                   help = "TV regularization weight")
parser.add_argument('--num_C',       default = 32,     type = int,                     help = "Spatial feature width")
parser.add_argument('--rank',        default = 3 ,     type = int,                     help = "Factorization rank")
parser.add_argument('--mixed',       default = 0,      type = int,   choices = (0, 1), help = "Mixed-noise mode")
parser.add_argument('--ds',          default = 0,      type = int,   choices = (0, 1), help = "Row subsampling mode")
parser.add_argument('--safeguard_q',  default = 0.99,   type = float,                   help = "Safeguard decay factor")
parser.add_argument('--data-dir',                      type = Path,                    help = "Override dataset_dir")
parser.add_argument('--output-dir',                    type = Path,                    help = "Output directory")
parser.set_defaults(save_intermediate=False)

# ------------------------ Data Configuration ----------------------- #
dataset_dir = './Dataset/'
data_list = ['PS_ball_S1']
noisy_type = 'Noisy_RHSI'


def run_case(data_name, input_key, args, data_dir, output):
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import numpy as np
    import scipy.io as sio
    import torch
    from optimization import ADMM_Iter

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    np.random.seed(1234)

    # ------------------------ Load data ------------------------ #
    data_path = (data_dir / data_name).with_suffix(".mat").resolve()
    data = sio.loadmat(data_path, variable_names=[input_key, "HR_RHSI"])
    reference_scale, noisy_scale = (81, 15) if data_name == 'PS_ball_S1' else (552, 53)
    reference = torch.from_numpy(data["HR_RHSI"]) / reference_scale
    noisy = torch.from_numpy(data[input_key]) / noisy_scale
    del data
    output.mkdir(parents=True, exist_ok=True)
    print("Case:", f"{data_name}__{input_key}", flush=True)
    print("Output:", output, flush=True)
    print(torch.mean(reference), torch.mean(noisy))

    # ----------------------- Optimization ---------------------- #
    previous_directory = Path.cwd()
    with TemporaryDirectory(prefix="factsd_") as temporary:
        (Path(temporary) / "Results").mkdir()
        try:
            os.chdir(temporary)
            result = ADMM_Iter(
                noisy.to(device), reference.to(device),
                args, index=data_name, save_path=str(output),
            )
        finally:
            os.chdir(previous_directory)
    final_path = next(output.glob(f"K{args.iter_num}_*.mat"), output / f"K{args.iter_num}.mat")
    print("Saved:", final_path, flush=True)
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    data_dir = (args.data_dir or ROOT / dataset_dir).resolve()
    for data_name in data_list:
        output = args.output_dir or ROOT / "Results" / data_name
        if args.output_dir is not None and len(data_list) > 1:
            output = output / data_name
        run_case(data_name, noisy_type, args, data_dir, output.resolve())


if __name__ == "__main__":
    main()
