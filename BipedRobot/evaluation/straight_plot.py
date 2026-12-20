"""Top view of every walk in straight_check.py's results: rows = policies, columns = knob u 1, 0.5, 0; solid lines with the measured sensor offset,
dotted without it; dashed grey = the straight line the robot was told to walk. Writes straight/straight_paths.png and .pdf. 25 Nov 2026.
Usage: straight_plot.py ARM:SEED [ARM:SEED ...]"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

V = os.path.dirname(os.path.abspath(__file__))
NAMES = {"r18bG": "straight policy", "r18b": "old robot policy (19 Nov)", "r18bH": "heading-input policy", "r18bGcaps": "robot pick: straight + smooth", "r18cGcaps": "straight + smooth, 60-ms delay"}
runs = [a.split(":") for a in sys.argv[1:]]
fig, ax = plt.subplots(len(runs), 3, figsize=(10, 3.1 * len(runs)), sharex=True, sharey=True, squeeze=False)
for i, (arm, seed) in enumerate(runs):
    d = json.load(open(f"{V}/straight/{arm}_s{seed}.json"))
    for j, u in enumerate(("1", "0.5", "0")):
        a = ax[i, j]
        a.plot([0, 0], [0, 6.5], color="#bbbbbb", lw=1, ls="--")
        for cond, style in (("offset", "-"), ("no_offset", ":")):
            st = d["settings"][f"u{u}_{cond}"]
            for w in st["walks"]:
                P = np.array(w["path"])
                a.plot(-P[:, 1], P[:, 0], ls=style, lw=1.0, color="#c0392b" if w["fell_at_s"] else "#1f5fa8", alpha=0.8)
            if cond == "offset":
                a.text(0.03, 0.97, f"60 s: heading {st['median_abs_heading_60s']:.0f} deg (median)\nsideways {st['median_abs_side_60s'] or float('nan'):.2f} m; up {st['upright']}/10",
                       transform=a.transAxes, va="top", fontsize=8)
        a.set_aspect("equal"); a.grid(alpha=0.3)
        if i == 0: a.set_title(f"knob u = {u}")
        if j == 0: a.set_ylabel(f"{NAMES.get(arm, arm)} (seed {seed})\nforward, m", fontsize=9)
        if i == len(runs) - 1: a.set_xlabel("sideways, m (right positive)")
fig.suptitle("Top view of 60-s walks, 10 new walk seeds each: solid with the measured sensor tilt, dotted without; red = fell; dashed = straight ahead", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.97))
os.makedirs(f"{V}/straight", exist_ok=True)
fig.savefig(f"{V}/straight/straight_paths.png", dpi=110); fig.savefig(f"{V}/straight/straight_paths.pdf")
print("wrote straight/straight_paths.png")
