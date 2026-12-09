"""Memory model, out-of-memory handling, Slurm split, checkpoints, merge and CLI."""

import json

import numpy as np
import pytest

from trg_tools import Settings, TransportRunner, TwistedRhombohedral, merge
from trg_tools.backend import NGPU
from trg_tools.transport import predicted_bytes, slurm_task

K = np.array([[0.0, 0.0], [0.2, 0.1], [0.4, -0.3], [0.1, 0.5], [0.3, 0.3]])
E = np.linspace(-0.5, 0.5, 8)


@pytest.fixture(scope="module")
def system():
    return TwistedRhombohedral(1).system()


def runner(system, k=K, e=E, **kw):
    kw = {"device": "cpu", "precision": "complex128", "log": None, **kw}
    return TransportRunner(system, k, e, Settings(eta=1e-2), **kw)


@pytest.fixture(scope="module")
def reference(system):
    return runner(system).run()["T"]


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(not NGPU, reason="GPU"))])
def test_measured_peak_below_prediction(device):
    s = TwistedRhombohedral(2, 1, 2).system()
    for dos in (False, True):
        r = TransportRunner(s, K[:2], E, Settings(eta=1e-2, dos=dos), device=device,
                            precision="complex128", log=None)
        mem = r.run()["metadata"]["memory"][-1]
        assert 0 < mem["measured"] <= mem["predicted"]


def test_batch_from_memory(system):
    r = runner(system)
    for B in (1, 3, 8):
        assert r.batch_for(predicted_bytes(r.sizes, B) / r.fraction, "complex128") == B


def test_batch_halving(system, reference, monkeypatch):
    r = runner(system)
    original = r._energies

    def energies(e, *args):            # batches of more than 2 energies "do not fit"
        if len(e) > 2:
            raise MemoryError
        return original(e, *args)

    monkeypatch.setattr(r, "_energies", energies)
    assert np.allclose(r.run()["T"], reference) and r.batch == 2


def test_stepdown(system, reference, monkeypatch):
    r = runner(system, precision="auto")
    original = r._energies

    def energies(*args):               # complex128 "does not fit"
        if r.dtype != np.complex64:
            raise MemoryError
        return original(*args)

    monkeypatch.setattr(r, "_energies", energies)
    T = r.run()["T"]
    assert r.dtype == np.complex64 and any("cannot hold" in e for e in r.events)
    assert abs(T - reference).max() < 1e-3


@pytest.mark.skipif(not NGPU, reason="GPU")
def test_gpu_pool_limit_moves_to_cpu(system):
    import cupy
    try:
        cupy.get_default_memory_pool().set_limit(size=2**20)
        r = runner(system, device="auto", precision="auto")
        r.run()
        assert r.b.name == "cpu" and any(e.startswith("skip") for e in r.events)
    finally:
        cupy.get_default_memory_pool().set_limit(size=0)


def test_slurm_task(monkeypatch):
    monkeypatch.setenv("SLURM_PROCID", "3")
    monkeypatch.setenv("SLURM_NTASKS", "8")
    assert slurm_task() == (3, 8)
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "5")
    monkeypatch.setenv("SLURM_ARRAY_TASK_COUNT", "6")
    monkeypatch.setenv("SLURM_ARRAY_TASK_MIN", "1")
    assert slurm_task() == (4, 6) and slurm_task(1, 2) == (1, 2)


def test_tasks_merge(system, reference, tmp_path):
    for task in range(3):
        runner(system, task=task, ntasks=3, output=str(tmp_path), arrays={"kdistance": np.arange(5.)}).run()
    with np.load(merge(str(tmp_path))) as f:
        assert np.allclose(f["T"], reference) and f["done"].all() and len(f["kdistance"]) == 5
        assert json.loads(str(f["metadata"]))["complete"]


def test_resume(system, reference, tmp_path, monkeypatch):
    r = runner(system, output=str(tmp_path), checkpoint_every=1)
    original, calls = r._kpoint, []

    def crash(k):
        if len(calls) == 2:
            raise KeyboardInterrupt
        calls.append(k)
        return original(k)

    monkeypatch.setattr(r, "_kpoint", crash)
    with pytest.raises(KeyboardInterrupt):
        r.run()
    r2 = runner(system, output=str(tmp_path))
    assert np.allclose(r2.run()["T"], reference) and "resume: 2/5 k-points done" in r2.events
    with pytest.raises(ValueError):
        runner(system, e=E + 0.1, output=str(tmp_path)).run()


def test_cli(tmp_path):
    from trg_tools.cli import main
    cfg = {"model": {"type": "tight_binding", "m": 1}, "kpoints": {"path": ["K", "G", "M"], "n": 4},
           "energies": {"start": -0.3, "stop": 0.3, "num": 3}, "run": {"device": "cpu"}}
    path, out = tmp_path / "cfg.json", str(tmp_path / "out")
    path.write_text(json.dumps(cfg))
    main(["plan", str(path)])
    for task in range(2):
        main(["run", str(path), "-o", out, "--task", str(task), "--ntasks", "2"])
    main(["merge", out])
    main(["plot", out + "/transmission.npz", "-o", str(tmp_path / "T.png")])
    main(["bands", str(path), "-o", str(tmp_path / "bands.png")])
    with np.load(out + "/transmission.npz") as f:
        assert f["T"].shape == (4, 3) and f["done"].all()
