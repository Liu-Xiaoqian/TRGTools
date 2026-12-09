"""T(E, k) over k-points and energies: memory planning, out-of-memory step-down, Slurm split.

* Each Slurm task (no MPI) takes a contiguous block of k-points and writes its own
  part file; `merge` joins them. A rerun resumes from the part file.
* Energies of one k-point run in batches; the batch size comes from the memory model.
* Step-down: configurations are tried in STEPDOWN order. If one energy does not fit,
  the next configuration is used; if a batch fails to allocate, the batch is halved.
"""

import glob
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass

import numpy as np

from .backend import NGPU, OOM, Backend, Timer
from .greens import device_green, shifted, surface_green

STEPDOWN = ("gpu:complex128", "gpu:complex64", "cpu:complex128", "cpu:complex64")
MARGIN, OVERHEAD = 1.15, 64 * 2**20          # allocator rounding; solver workspaces


@dataclass
class Settings:
    eta: float = 1e-3         # broadening (eV)
    alpha: float = 0.5        # mixing of the surface Green's function iteration
    tol: float = 1e-5         # allclose(atol) of the iteration
    rtol: float = 1e-5        # allclose(rtol) of the iteration
    max_iter: int = 500       # unconverged points are flagged, not dropped
    dos: bool = False         # DOS needs all device columns (more memory)


def predicted_bytes(s, batch, precision="complex128", dos=False):
    """Peak memory: the arrays each stage holds, per energy, times the batch (see README).

    lead    3n^2 + 3nu + 5u^2 + ru + r^2    z-h, its copy and the solver's, columns U, G0, Gi
    device  3n_D^2 + 2n_D m + 6c^2          m = c_L (T only) or n_D (DOS)
    """
    lead = lambda x: 3 * s[f"n_{x}"] ** 2 + 3 * s[f"n_{x}"] * s[f"u_{x}"] + 5 * s[f"u_{x}"] ** 2 \
        + s[f"r_{x}"] * s[f"u_{x}"] + s[f"r_{x}"] ** 2
    nD, cL, cR = s["n_device"], s["c_L"], s["c_R"]
    device = 3 * nD**2 + 2 * nD * (nD if dos else cL) + 6 * max(cL, cR) ** 2
    per_energy = max(lead("L"), cL**2 + lead("R"), cL**2 + cR**2 + device)
    fixed = s["n_L"] ** 2 + s["n_R"] ** 2 + 2 * nD**2      # dense H(k) blocks
    item = 16 if precision == "complex128" else 8
    return int(item * (fixed + batch * per_energy) * MARGIN + OVERHEAD)


def slurm_task(task=None, ntasks=None):
    """(task, ntasks) from arguments, else a Slurm job array, else Slurm tasks (srun)."""
    if task is not None or ntasks is not None:
        return int(task or 0), int(ntasks or 1)
    e = os.environ
    if "SLURM_ARRAY_TASK_COUNT" in e:
        return (int(e["SLURM_ARRAY_TASK_ID"]) - int(e.get("SLURM_ARRAY_TASK_MIN", 0)),
                int(e["SLURM_ARRAY_TASK_COUNT"]))
    return int(e.get("SLURM_PROCID", 0)), int(e.get("SLURM_NTASKS", 1))


def save_npz(path, **arrays):
    """Write atomically: a killed job leaves the previous file, never a broken one."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(path + ".tmp", path)


class TransportRunner:
    def __init__(self, system, kpoints, energies, settings=None, device="auto",
                 precision="auto", memory_fraction=0.9, max_batch=None, task=None, ntasks=None,
                 output=None, checkpoint_every=10, info=None, arrays=None, log=print):
        self.system, self.settings = system, settings or Settings()
        self.k = np.atleast_2d(np.asarray(kpoints, dtype=float))
        self.E = np.atleast_1d(np.asarray(energies, dtype=float))
        self.configs = [c.split(":") for c in STEPDOWN
                        if device in ("auto", c[:3]) and precision in ("auto", c[4:])
                        and (c[:3] == "cpu" or NGPU)]
        self.fraction, self.max_batch = memory_fraction, max_batch
        self.task, self.ntasks = slurm_task(task, ntasks)
        self.index = np.array_split(np.arange(len(self.k)), self.ntasks)[self.task]
        self.output, self.every = output, checkpoint_every
        self.info = info or {}               # model description: saved and part of the hash
        self.arrays = arrays or {}           # extra arrays saved as-is (k-path axis, weights)
        self.log = log or (lambda *a, **k: None)
        self.sizes = system.sizes()
        self.events, self.memory, self.timer = [], [], Timer()

    # ------------------------------------------------------------- planning
    def batch_for(self, free, precision):
        """Largest batch whose predicted peak fits in memory_fraction x free (0: none)."""
        B = min(len(self.E), self.max_batch or len(self.E))
        while B and predicted_bytes(self.sizes, B, precision, self.settings.dos) > self.fraction * free:
            B -= 1
        return B

    def plan(self):
        """[(config, free bytes, batch, predicted bytes)] without computing anything."""
        out = []
        for dev, prec in self.configs:
            free = Backend(dev).free_bytes()
            B = self.batch_for(free, prec)
            out.append((f"{dev}:{prec}", free, B, predicted_bytes(self.sizes, max(B, 1), prec,
                                                                  self.settings.dos)))
        return out

    def _event(self, message):
        self.events.append(message)
        self.log(f"[task {self.task}] {message}", flush=True)

    def _record_memory(self):
        if self.memory:                      # measured peak of the current configuration
            self.memory[-1]["measured"] = self.peak

    def _use(self, start):
        """Switch to the first configuration from ``start`` on whose single energy fits."""
        for i in range(start, len(self.configs)):
            dev, prec = self.configs[i]
            b = Backend(dev)
            b.release()
            free = b.free_bytes()
            B = self.batch_for(free, prec)
            if B == 0:
                self._event(f"skip {dev}:{prec}: one energy does not fit in {free / 2**20:.0f} MiB")
                continue
            self._record_memory()
            self.b, self.dtype, self.batch, self.config = b, np.dtype(prec), B, i
            self.timer.backend, self.peak = b, 0
            b.reset_peak()
            predicted = predicted_bytes(self.sizes, B, prec, self.settings.dos)
            self.memory.append({"config": f"{dev}:{prec}", "batch": B, "predicted": predicted,
                                "measured": None})
            self._event(f"use {dev}:{prec}, batch {B}, predicted peak {predicted / 2**20:.0f} MiB"
                        f" of {free / 2**20:.0f} MiB free")
            return
        raise MemoryError("No configuration fits in memory (see `plan`).")

    # ------------------------------------------------------------ computing
    def _energies(self, E, leads, HD):
        """T (and DOS) at one k-point for a batch of energies."""
        st, xp = self.settings, self.b.xp
        z = xp.asarray(E + 1j * st.eta, dtype=self.dtype)
        sigmas, iterations, bad = [], [], np.zeros(len(E), bool)
        for name, (h, t, v, U, rows, C) in zip(("lead_left", "lead_right"), leads):
            with self.timer(name):
                g, it, todo = surface_green(self.b, shifted(xp, z, h), t, U, rows,
                                            st.alpha, st.tol, st.rtol, st.max_iter)
                sigmas.append((v @ g @ v.conj().T, C))
                iterations.append(it)
                bad[todo] = True
                del g
        with self.timer("device"):
            out = device_green(self.b, shifted(xp, z, HD), sigmas, st.dos, self.system.layers)
        out.update(iterations=np.stack(iterations, axis=1), unconverged=bad)
        return out

    def _kpoint(self, k):
        b, s = self.b, self.system
        with self.timer("hamiltonian"):
            dense = lambda op: b.asarray(op(k), self.dtype)
            idx = lambda a: b.asarray(a)
            leads = [(dense(l.h), dense(l.tU), dense(l.vU), idx(l.U), idx(l.rows), idx(l.C))
                     for l in (s.left, s.right)]
            HD = dense(s.device)
        parts, start = [], 0
        while start < len(self.E):
            E = self.E[start:start + self.batch]
            try:
                parts.append(self._energies(E, leads, HD))
                start += len(E)
            except OOM:
                b.release()
                if self.batch == 1:
                    raise
                self.batch //= 2
                self._event(f"out of memory: batch -> {self.batch}")
        self.peak = max(self.peak, b.peak())
        return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}

    # -------------------------------------------------------------- running
    def _hash(self):
        record = {"settings": asdict(self.settings), "info": self.info, "sizes": self.sizes,
                  "E": self.E.tolist(), "k": self.k.tolist()}
        return hashlib.sha256(json.dumps(record, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def _path(self):
        return os.path.join(self.output, f"part-{self.task:04d}-of-{self.ntasks:04d}.npz")

    def _metadata(self, elapsed):
        return {"hash": self._hash(), "settings": asdict(self.settings), "info": self.info,
                "sizes": self.sizes, "task": self.task, "ntasks": self.ntasks,
                "device": self.b.info(), "memory": self.memory, "events": self.events,
                "timings": dict(self.timer.seconds), "elapsed": elapsed}

    def _save(self, res, elapsed):
        self._record_memory()
        save_npz(self._path(), metadata=json.dumps(self._metadata(elapsed), default=str),
                 kpoints=self.k, energies=self.E, k_index=self.index, **self.arrays, **res)

    def run(self):
        """Compute this task's k-points; return the result arrays and metadata."""
        nk, nE, st = len(self.index), len(self.E), self.settings
        res = {"T": np.full((nk, nE), np.nan), "iterations": np.zeros((nk, nE, 2), int),
               "unconverged": np.zeros((nk, nE), bool), "done": np.zeros(nk, bool)}
        if st.dos:
            res["dos"] = np.full((nk, nE), np.nan)
            res["layer_dos"] = np.full((nk, nE, self.system.layers.max() + 1), np.nan)
        if self.output and os.path.exists(self._path()):
            with np.load(self._path()) as f:
                if json.loads(str(f["metadata"]))["hash"] != self._hash():
                    raise ValueError(f"{self._path()} has other settings; use another output.")
                res = {key: f[key] for key in res}
            self._event(f"resume: {res['done'].sum()}/{nk} k-points done")
        t0 = time.perf_counter()
        self._use(0)
        for n, p in enumerate(np.flatnonzero(~res["done"]), 1):
            tk = time.perf_counter()
            while True:
                try:
                    out = self._kpoint(self.k[self.index[p]])
                    break
                except OOM:
                    self._event(f"{self.b.name}:{self.dtype} cannot hold one energy")
                    self._use(self.config + 1)
            for key, value in out.items():
                res[key][p] = value
            res["done"][p] = True
            self.log(f"[task {self.task}/{self.ntasks}] k {n} (global {self.index[p]}) "
                     f"{time.perf_counter() - tk:.2f} s, unconverged {out['unconverged'].sum()}",
                     flush=True)
            if self.output and n % self.every == 0:
                self._save(res, time.perf_counter() - t0)
        if self.output:
            self._save(res, time.perf_counter() - t0)
        self._record_memory()
        return dict(res, metadata=self._metadata(time.perf_counter() - t0))


def merge(output):
    """Join the part files in ``output`` into output/transmission.npz (missing k: NaN)."""
    parts = sorted(glob.glob(os.path.join(output, "part-*-of-*.npz")))
    with np.load(parts[0]) as f:
        meta = json.loads(str(f["metadata"]))
        nk = len(f["kpoints"])
        results = [key for key in ("T", "dos", "layer_dos", "iterations", "unconverged", "done")
                   if key in f.files]
        merged = {key: f[key] for key in f.files if key not in results + ["k_index", "metadata"]}
        for key in results:
            fill = np.nan if f[key].dtype.kind == "f" else 0
            merged[key] = np.full((nk,) + f[key].shape[1:], fill, f[key].dtype)
    tasks = []
    for path in parts:
        with np.load(path) as f:
            m = json.loads(str(f["metadata"]))
            assert m["hash"] == meta["hash"], f"{path} belongs to another run"
            for key in results:
                merged[key][f["k_index"]] = f[key]
            tasks.append({key: m[key] for key in ("task", "device", "memory", "timings", "elapsed")})
    merged["metadata"] = json.dumps(dict(meta, tasks=tasks, complete=bool(merged["done"].all())))
    path = os.path.join(output, "transmission.npz")
    save_npz(path, **merged)
    return path
