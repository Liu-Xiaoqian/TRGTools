#!/bin/bash
# EPFL Jed (CPU, 72 cores per node): 8 tasks x 9 BLAS threads.
#   sbatch scripts/jed.sbatch examples/tb_m6.json results/tb_m6_cpu
#SBATCH --job-name=trg-cpu
#SBATCH --account=EDIT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=9
#SBATCH --mem=0
#SBATCH --time=02:00:00
set -euo pipefail
module load gcc python openblas         # EDIT for the current SCITAS stack
source "${TRG_VENV:-$HOME/trg-venv}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
srun python -m trg_tools.cli run "$1" -o "$2" --device cpu
python -m trg_tools.cli merge "$2"
