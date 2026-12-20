"""Figure for the hardware result (27 Nov 2026): the knob test on the robot next to the simulator's prediction, measured and commanded joint shake
before and after the switch, one line per counted run (robot_dial_analysis.py's windows and metrics). Tightening (1 -> 0) and loosening (0 -> 1)
in two colours, labelled directly. Usage: robot_result_figure.py OUT_PREFIX "ROBOT_GLOB" ["SIM_GLOB"]  -> OUT_PREFIX.pdf / .png"""
import glob
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from robot_dial_analysis import analyse  # noqa: E402

TIGHT, LOOSE, INK, MUTED = "#1f5fa8", "#c8641b", "#1b2330", "#6b7685"  # blue / orange: distinct in the common colour-vision deficiencies


def rows(pattern):
    out = [r for r in (analyse(p) for p in sorted(glob.glob(pattern))) if r and r.get("counted")]
    for r in out:
        r["tight"] = min(r["u1"]) < min(r["u0"])
    return out


out_prefix, robot_glob = sys.argv[1], sys.argv[2]
sim_glob = sys.argv[3] if len(sys.argv) > 3 else None
sets = [("Robot", rows(robot_glob))] + ([("Simulator prediction", rows(sim_glob))] if sim_glob else [])
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
fig, ax = plt.subplots(1, 2 * len(sets), figsize=(3.6 * len(sets), 2.6), sharey="row", squeeze=False)
for i, (name, rs) in enumerate(sets):
    for j, (key, label) in enumerate((("joint_shake", "measured"), ("cmd_shake", "commanded"))):
        a = ax[0, 2 * i + j]
        for r in rs:
            col = TIGHT if r["tight"] else LOOSE
            a.plot([0, 1], [r["before"][key], r["after"][key]], color=col, lw=1.6, marker="o", ms=4, alpha=0.9)
        n_t, n_l = sum(r["tight"] for r in rs), sum(not r["tight"] for r in rs)
        a.set_xticks([0, 1]); a.set_xticklabels(["before", "after"]); a.set_xlim(-0.3, 1.6)
        a.set_title(f"{name}\n{label} shake", fontsize=8, color=INK)
        a.grid(axis="y", alpha=0.25, lw=0.5)
        for spine in ("top", "right"):
            a.spines[spine].set_visible(False)
        if rs:
            yt = [r["after"][key] for r in rs if r["tight"]]; yl = [r["after"][key] for r in rs if not r["tight"]]
            if yt: a.text(1.08, sum(yt) / len(yt), f"1 → 0 ({n_t})", color=TIGHT, va="center", fontsize=7.5)
            if yl: a.text(1.08, sum(yl) / len(yl), f"0 → 1 ({n_l})", color=LOOSE, va="center", fontsize=7.5)
        if 2 * i + j == 0:
            a.set_ylabel("joint shake, 5–25 Hz rms (deg)")
fig.tight_layout(pad=0.4)
fig.savefig(out_prefix + ".pdf"); fig.savefig(out_prefix + ".png", dpi=160)
print("written", out_prefix, {name: len(r) for name, r in sets})
