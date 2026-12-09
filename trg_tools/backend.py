"""NumPy (CPU) / CuPy (GPU) backend, memory queries and a phase timer."""

import os
import platform
import time
import tracemalloc
from collections import defaultdict
from contextlib import contextmanager

import numpy as np

try:
    import cupy as cp
    NGPU = cp.cuda.runtime.getDeviceCount()
except Exception:                                   # no CuPy or no CUDA device
    cp, NGPU = None, 0

OOM = (MemoryError,) + ((cp.cuda.memory.OutOfMemoryError,) if cp else ())


class Backend:
    """'cpu' (NumPy) or 'gpu' (CuPy). Slurm task with SLURM_LOCALID=i uses GPU i % NGPU."""

    def __init__(self, name):
        if name == "gpu" and not NGPU:
            raise RuntimeError("GPU requested but CuPy or a CUDA device is missing.")
        self.name = name
        self.xp = cp if name == "gpu" else np
        if name == "gpu":
            cp.cuda.Device(int(os.environ.get("SLURM_LOCALID", 0)) % NGPU).use()

    def asarray(self, a, dtype=None):
        return self.xp.asarray(a, dtype=dtype)

    def asnumpy(self, a):
        return cp.asnumpy(a) if self.name == "gpu" else np.asarray(a)

    def sync(self):
        if self.name == "gpu":
            cp.cuda.get_current_stream().synchronize()

    def free_bytes(self):
        """GPU: free device memory + cached pool blocks (within a pool limit). CPU: MemAvailable."""
        if self.name == "gpu":
            pool = cp.get_default_memory_pool()
            free = cp.cuda.runtime.memGetInfo()[0] + pool.total_bytes() - pool.used_bytes()
            return min(free, pool.get_limit() - pool.used_bytes()) if pool.get_limit() else free
        with open("/proc/meminfo") as f:
            return next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable"))

    def release(self):
        if self.name == "gpu":
            cp.get_default_memory_pool().free_all_blocks()

    def reset_peak(self):
        """Start measuring the peak: GPU pool size (it only grows), or tracemalloc on CPU."""
        self.release()
        if self.name == "cpu":
            tracemalloc.start()
            tracemalloc.reset_peak()

    def peak(self):
        if self.name == "gpu":
            return cp.get_default_memory_pool().total_bytes()
        return tracemalloc.get_traced_memory()[1]

    def info(self):
        out = {"backend": self.name, "host": platform.node(),
               "slurm_procid": os.environ.get("SLURM_PROCID")}
        if self.name == "gpu":
            dev = cp.cuda.Device()
            name = cp.cuda.runtime.getDeviceProperties(dev.id)["name"]
            out.update(gpu=dev.id, gpu_name=name.decode(), gpu_bytes=dev.mem_info[1])
        return out


class Timer:
    """Wall time per phase, GPU-synchronised, with NVTX ranges for Nsight Systems."""

    def __init__(self):
        self.backend, self.seconds = None, defaultdict(float)

    @contextmanager
    def __call__(self, name):
        gpu = self.backend is not None and self.backend.name == "gpu"
        if gpu:
            cp.cuda.nvtx.RangePush(name)
        t0 = time.perf_counter()
        yield
        if self.backend is not None:
            self.backend.sync()
        self.seconds[name] += time.perf_counter() - t0
        if gpu:
            cp.cuda.nvtx.RangePop()
