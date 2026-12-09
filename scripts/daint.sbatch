#!/bin/bash
# CSCS Daint (Alps, GH200): one Slurm task per GPU, each task takes a block of k-points.
#   sbatch scripts/daint.sbatch examples/tb_m6.json results/tb_m6
#SBATCH --job-name=trg
#SBATCH --account=EDIT                  # your project
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4             # 4 GH200 per node
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=72              # Grace cores, used if the run steps down to CPU
#SBATCH --time=01:00:00
##SBATCH --uenv=EDIT --view=EDIT        # a uenv with Python; venv with `pip install -e .[gpu]`
set -euo pipefail
source "${TRG_VENV:-$SCRATCH/trg-venv}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -m trg_tools.cli plan "$1"
srun python -m trg_tools.cli run "$1" -o "$2"
python -m trg_tools.cli merge "$2"
