"""Strong scaling from runs with 1, 2, 4, ... Slurm tasks (wall time = slowest task).

    python scripts/scaling.py results/scaling/n1 results/scaling/n2 results/scaling/n4
"""
import glob
import json
import sys

import numpy as np

runs = []
for d in sys.argv[1:]:
    t = [json.loads(str(np.load(f)["metadata"]))["elapsed"] for f in glob.glob(d + "/part-*.npz")]
    runs.append((len(t), max(t), min(t)))
runs.sort()
print("tasks   wall(s)  fastest(s)  speed-up  efficiency")
for n, wall, fast in runs:
    s = runs[0][1] / wall * runs[0][0]
    print(f"{n:5d} {wall:9.1f} {fast:11.1f} {s:9.2f} {s / n:11.2f}")
