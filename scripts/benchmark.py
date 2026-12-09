"""CPU vs GPU time per (k, E) point and predicted vs measured peak memory.

    python scripts/benchmark.py --m 4 6 8 10 -o bench.json
"""
import argparse
import json
import time

import numpy as np

from trg_tools import Settings, TransportRunner, TwistedRhombohedral
from trg_tools.backend import NGPU

p = argparse.ArgumentParser()
p.add_argument("--m", type=int, nargs="+", default=[4, 6, 8])
p.add_argument("--energies", type=int, default=16)
p.add_argument("-o", "--output", default="bench.json")
a = p.parse_args()

rows = []
for m in a.m:
    model = TwistedRhombohedral(m)
    s, k = model.system(), [model.points()["K"]]
    E = np.linspace(-0.3, 0.3, a.energies)
    for device in ["cpu"] + ["gpu"] * bool(NGPU):
        TransportRunner(s, k, E[:2], device=device, log=None).run()          # warm-up
        t = time.perf_counter()
        r = TransportRunner(s, k, E, Settings(eta=1e-2), device=device, precision="complex128",
                            log=None).run()
        meta = r["metadata"]
        rows.append(dict(m=m, device=device, sizes=s.sizes(), timings=meta["timings"],
                         seconds_per_point=(time.perf_counter() - t) / len(E), **meta["memory"][-1]))
        print(json.dumps({x: rows[-1][x] for x in ("m", "device", "seconds_per_point", "predicted", "measured")}))
json.dump(rows, open(a.output, "w"), indent=1)
