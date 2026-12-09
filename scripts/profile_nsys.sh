#!/bin/bash
# Nsight Systems trace of a short GPU run (3 k-points). NVTX ranges per phase:
# hamiltonian, lead_left, lead_right, device. Open profile/trg.nsys-rep in the GUI.
#   srun -n1 --gpus-per-task=1 scripts/profile_nsys.sh examples/tb_m6.json
set -euo pipefail
mkdir -p profile
nsys profile -o profile/trg --force-overwrite=true --trace=cuda,nvtx,osrt,cublas \
    --cuda-memory-usage=true python -m trg_tools.cli run "$1" -o profile/run \
    --device gpu --task 0 --ntasks 1 --k-limit 3
nsys stats --report nvtx_sum,cuda_gpu_kern_sum,cuda_gpu_mem_size_sum profile/trg.nsys-rep
