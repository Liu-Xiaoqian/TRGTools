"""Command line (config format: README).

    python -m trg_tools.cli plan  config.json              sizes and memory plan, no compute
    python -m trg_tools.cli run   config.json -o out/      this Slurm task's k-points
    python -m trg_tools.cli merge out/                     join part files
    python -m trg_tools.cli plot  out/transmission.npz     T(E, k) map and <T>(E)
    python -m trg_tools.cli bands config.json              slab + projected bulk bands
"""

import argparse
import json
import os

import numpy as np

from .transport import Settings, TransportRunner, merge


def models(cfg):
    """[(subdirectory, model)]: one tight-binding model, or one continuum model per valley."""
    spec = dict(cfg["model"])
    if spec.pop("type", "tight_binding") == "tight_binding":
        from .models.tight_binding import TwistedRhombohedral
        return [("", TwistedRhombohedral(**spec))]
    from .models.continuum import ContinuumRhombohedral
    return [(f"valley{v:+d}", ContinuumRhombohedral(valley=v, **spec))
            for v in spec.pop("valleys", [1, -1])]


def kpoints(cfg, model):
    """(k, extra arrays saved with the result)."""
    spec = cfg.get("kpoints", {"path": ["K", "G", "M", "K"], "n": 60})
    if "path" in spec:
        k, dist, ticks = model.kpath(spec["path"], spec.get("n", 60))
        return k, {"kdistance": dist, "kticks": ticks, "klabels": np.array(spec["path"])}
    if "mesh" in spec:
        k, w = model.kmesh(spec["mesh"])
        return k, {"kweights": w}
    if "line" in spec:
        k, dist, ticks = model.kline(**spec["line"])
        return k, {"kdistance": dist, "kticks": ticks}
    k = np.array(spec["list"], dtype=float)
    return k, {"kdistance": np.arange(len(k), dtype=float)}


def runner(cfg, model, output=None, log=print, **override):
    run = {**cfg.get("run", {}), **{key: v for key, v in override.items() if v is not None}}
    k, extra = kpoints(cfg, model)
    n = run.pop("k_limit", None)                     # first N k-points (profiling, tests)
    if n:
        k, extra = k[:n], {key: (v[:n] if key in ("kdistance", "kweights") else v)
                           for key, v in extra.items()}
    e = cfg["energies"]
    E = e["list"] if "list" in e else np.linspace(e["start"], e["stop"], e["num"])
    return TransportRunner(model.system(), k, E, Settings(**cfg.get("transport", {})),
                           output=output, info=model.params, arrays=extra, log=log, **run)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m trg_tools.cli", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("plan", "run", "merge", "plot", "bands"))
    p.add_argument("path", help="config.json, output directory or transmission.npz")
    p.add_argument("-o", "--output", help="output directory (run) or file (plot, bands)")
    p.add_argument("--device", choices=("auto", "gpu", "cpu"))
    p.add_argument("--precision", choices=("auto", "complex128", "complex64"))
    p.add_argument("--max-batch", type=int)
    p.add_argument("--task", type=int)
    p.add_argument("--ntasks", type=int)
    p.add_argument("--k-limit", type=int, help="only the first N k-points")
    p.add_argument("--memory-limit-gb", type=float, help="cap CuPy's pool (test the step-down)")
    a = p.parse_args(argv)
    override = dict(device=a.device, precision=a.precision, max_batch=a.max_batch,
                    task=a.task, ntasks=a.ntasks, k_limit=a.k_limit)

    if a.command == "merge":
        dirs = [os.path.join(a.path, d) for d in sorted(os.listdir(a.path)) if d.startswith("valley")]
        for d in dirs or [a.path]:
            print(merge(d))
        return
    if a.command == "plot":
        return plot(a.path, a.output or "transmission.png")
    cfg = json.load(open(a.path))
    if a.command == "bands":
        return bands(cfg, a.output or "bands.png")
    if a.memory_limit_gb:
        import cupy
        cupy.get_default_memory_pool().set_limit(size=int(a.memory_limit_gb * 2**30))
    for sub, model in models(cfg):
        if a.command == "plan":
            r = runner(cfg, model, log=None, **override)
            print(sub or "model", json.dumps(model.params), "\n ", json.dumps(r.sizes))
            print(f"  {len(r.k)} k-points ({len(r.index)} in task {r.task}/{r.ntasks}), {len(r.E)} energies")
            for config, free, B, peak in r.plan():
                print(f"  {config:15s} free {free / 2**30:7.2f} GiB -> " +
                      (f"batch {B}, peak {peak / 2**20:.0f} MiB" if B else "does not fit"))
        else:
            runner(cfg, model, os.path.join(a.output, sub), **override).run()


def plot(path, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .bands import plot_transmission

    f = np.load(path)
    T, E = f["T"], f["energies"]
    dist = f["kdistance"] if "kdistance" in f else np.arange(len(T))
    w = f["kweights"] if "kweights" in f else np.full(len(T), 1 / len(T))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    plot_transmission(ax[0], dist, E, T, f.get("kticks"), f.get("klabels"))
    ax[1].plot(E, np.nansum(T * w[:, None], axis=0))
    ax[1].set(xlabel="E (eV)", ylabel=r"$\langle T \rangle_k$")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    print(output)


def bands(cfg, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .bands import bulk_bands, plot_bands, plot_bulk, slab_bands

    ms = models(cfg)
    fig, axes = plt.subplots(1, len(ms), figsize=(5 * len(ms), 4), squeeze=False)
    for ax, (sub, model) in zip(axes[0], ms):
        s, (k, extra) = model.system(), kpoints(cfg, model)
        dist = extra.get("kdistance", np.arange(len(k)))
        plot_bulk(ax, dist, bulk_bands(s.left, k), "tab:blue")
        plot_bulk(ax, dist, bulk_bands(s.right, k), "tab:orange")
        e = cfg["energies"]
        plot_bands(ax, dist, slab_bands(s, k), extra.get("kticks"), extra.get("klabels"),
                   ylim=(e["start"], e["stop"]) if "start" in e else None)
        ax.set_title(sub or "bands (blue: bottom lead, orange: top lead)")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    print(output)


if __name__ == "__main__":
    main()
