# TRGTools

Quantum transport through a twist stacking fault in rhombohedral graphite (TRG): two semi-infinite ABC graphite blocks, one rotated by θ. It computes the Landauer transmission T(E, k), the DOS, and topological invariants (Berry, Zak and Chern) for a tight-binding or a continuum (k·p) model. It runs on CPU (NumPy) or GPU (CuPy), plans its memory before allocating, and splits k-points over Slurm tasks.

Physics: X. Liu *et al.*, [Phys. Rev. B](https://journals.aps.org/prb/abstract/10.1103/9nng-3m6q), [arXiv:2512.20493](https://arxiv.org/abs/2512.20493).

## Install

Requires Python 3.10+, NumPy, and SciPy; CuPy is optional.

```bash
python -m pip install -e .            # CPU
python -m pip install -e ".[gpu,plot]" # + cupy-cuda12x, matplotlib
```

## Usage

```python
import numpy as np
from trg_tools import TwistedRhombohedral, TransportRunner, Settings

model = TwistedRhombohedral(m=6, n_bottom=1, n_top=1, stacking="ABC-ABC")
k, dist, ticks = model.kpath(("K", "G", "M", "K"), n=40)
res = TransportRunner(model.system(), k, np.linspace(-0.3, 0.3, 61), Settings(eta=1e-3)).run()
res["T"]          # (n_k, n_E); res["unconverged"] flags points where the lead iteration did not converge
```

`ContinuumRhombohedral(theta, n_bottom, n_top, stacking, valley, Qcut)` is the continuum model of SusceptibilityTools, one valley at a time. Both models return the same `TransportSystem`.

Command line, with a JSON config (see [examples/](examples/)):

```bash
python -m trg_tools.cli plan  examples/tb_m6.json            # sizes and memory plan
python -m trg_tools.cli run   examples/tb_m6.json -o out/    # this task's k-points
python -m trg_tools.cli merge out/                           # -> out/transmission.npz
python -m trg_tools.cli plot  out/transmission.npz -o T.png
python -m trg_tools.cli bands examples/tb_m6.json -o bands.png
```

Config sections: `model` (`"type": "tight_binding"` or `"continuum"` plus model arguments), `kpoints` (`path`, `mesh`, `line` or `list`), `energies`, `transport` (`eta`, `alpha`, `tol`, `rtol`, `max_iter`, `dos`), and `run` (`device`, `precision`, `memory_fraction`, `max_batch`, `checkpoint_every`).

## Method

For each k and z = E + iη:

```text
lead     g = (z - h - t g t†)^-1        mixing iteration: Gi = α G0 + (1-α) Gi, G0 = (z - h - t Gi t†)^-1
device   G = (z - H_D - Σ_L - Σ_R)^-1,   Σ = v g v†,  Γ = i(Σ - Σ†)
         T = Tr[Γ_R G_RL Γ_L G_RL†],     DOS = -Im Tr G / π
```

No inverse is formed. The lead iteration solves only the columns U that `t` and `v` touch: an n × u system instead of n × n, and u = n/2 with dimer interlayer coupling. The device solves only the left-contact columns, or all columns when the DOS is requested. Energies are solved in batches (`xp.linalg.solve`).

## Topology

```python
from trg_tools.bands import slab
from trg_tools.topology import berry_phase, zak_phase, chern_number

zak_phase(system.left, k)                        # Zak phase along kz of the lead bulk (units of pi)
berry_phase(system.left.h, kloop)                # Wilson loop of the states below E_F on a closed loop
H = slab(system, n_lead=0)                       # device (+ lead layers) as one k-operator
kmesh, w = model.kmesh(18)
chern_number(H, kmesh, w, model.bz_area, ef=0)   # Chern number of the states below E_F
```

All three use the states below `ef`, which must be gapped along the loop or mesh. The Zak phase is π inside the nodal ring of rhombohedral graphite, where the surface flat bands are. The Chern number integrates the Kubo Berry curvature with the exact dH/dk, so it works for both models; use the continuum model, one valley at a time, for valley Chern numbers.

## Memory and GPU

- **Plan**: a memory model gives the peak bytes for a batch of B energies, and the runner picks the largest B that fits in `memory_fraction` × free memory. The measured peak (CuPy pool, or `tracemalloc` on CPU) is saved next to the prediction.
- **Step-down**: gpu:complex128 → gpu:complex64 → cpu:complex128 → cpu:complex64. Configurations that cannot hold one energy are skipped. An out-of-memory error halves the batch; if one energy still fails, the run continues on the next configuration. Try it with `run ... --memory-limit-gb 0.05`.
- **Storage**: the Hamiltonian blocks are sparse (CSR, one matrix per lattice vector or per k-coefficient). Dense matrices exist only for the current k-point.

## Parallel runs (Slurm, no MPI)

Each Slurm task (`SLURM_PROCID`, a job array, or `--task/--ntasks`) takes a contiguous block of k-points. It uses GPU `SLURM_LOCALID % n_gpu` and writes its own `part-XXXX-of-YYYY.npz` every few k-points. A rerun resumes from the part file. `merge` joins the parts.

- `scripts/daint.sbatch`: Daint GH200, one task per GPU.
- `scripts/jed.sbatch`: Jed, CPU only.
- `scripts/profile_nsys.sh`: Nsight Systems trace with NVTX ranges `hamiltonian`, `lead_left`, `lead_right`, `device`.
- `scripts/benchmark.py`: CPU vs GPU timing and memory.
- `scripts/scaling.py`: strong scaling from runs with different task counts.

## Performance

*To be measured on CSCS Daint (GH200) and EPFL Jed.*

## Output

`transmission.npz` holds:

- `T`, `unconverged`, `iterations`, and `done`;
- `dos` and `layer_dos` (if requested);
- `kpoints` and `energies`;
- the path axis (`kdistance`, `kticks`, `klabels`) or `kweights`;
- `metadata`, a JSON string with the settings, model, device, predicted and measured memory, per-phase timings, and step-down events.

## Structure

```text
trg_tools/
├── models/tight_binding.py   # atomistic model, commensurate (m, 1) cell
├── models/continuum.py       # k·p model (from SusceptibilityTools)
├── lattice.py                # geometry, Slater–Koster hoppings, k paths
├── system.py                 # sparse k-operators, leads, transport system
├── greens.py                 # surface Green's function, transmission, DOS
├── transport.py              # runner: memory plan, step-down, Slurm split, files
├── backend.py                # NumPy/CuPy switch, memory queries, NVTX timer
├── bands.py                  # bulk and slab bands, plots
├── topology.py               # Berry phase, Zak phase, Chern number
└── cli.py                    # command line
```

Run the tests with `python -m pytest tests`. The GPU tests are skipped without CUDA.
