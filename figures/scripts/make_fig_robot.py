"""29 Nov 2026: the paper's real-robot knob figure (figures_v5/fig_robot_knob.pdf/.png): measured and commanded joint shake (5-25 Hz rms, hip pitch
and knee) over the 5 s before and the 1-6 s after the switch, one line per counted run with an exact 1 -> 0 or 0 -> 1 switch (the registered
rule's runs; intermediate switches are left out), windows and metrics from v2/robot_dial_analysis.py. Column width, for the RA-L and journal
versions. Usage: make_fig_robot.py "RUN_GLOB" [POLICY_FILE_NAME]   (default: every policy in the glob)"""
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "../../BipedRobot/evaluation")
from robot_dial_analysis import analyse  # noqa: E402

TIGHT, LOOSE, INK, MUTED = "#1f5fa8", "#c8641b", "#1b2330", "#6b7685"  # blue / orange: distinct in the common colour-vision deficiencies


def exact(r):
    lo, hi = round(min(r["u0"]), 2), round(min(r["u1"]), 2)
    return (lo, hi) in ((1.0, 0.0), (0.0, 1.0)), lo > hi


pattern = sys.argv[1]
policy = sys.argv[2] if len(sys.argv) > 2 else None
rows = []
for p in sorted(glob.glob(pattern)):
    if not Path(p, "summary.json").is_file():
        continue
    r = analyse(p)
    if not r or not r.get("counted") or (policy and r["policy"] != policy):
        continue
    ok, tight = exact(r)
    if ok:
        r["tight"] = tight
        rows.append(r)
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.9), sharey=True)
for j, (key, label) in enumerate((("joint_shake", "measured (encoders)"), ("cmd_shake", "commanded (targets)"))):
    a = ax[j]
    for r in rows:
        a.plot([0, 1], [r["before"][key], r["after"][key]], color=TIGHT if r["tight"] else LOOSE, lw=1.1, marker="o", ms=2.8, alpha=0.85)
    n_t, n_l = sum(r["tight"] for r in rows), sum(not r["tight"] for r in rows)
    a.set_xticks([0, 1]); a.set_xticklabels(["before", "after"]); a.set_xlim(-0.25, 1.75)
    a.set_title(label, fontsize=7.5, color=INK)
    a.grid(axis="y", alpha=0.25, lw=0.5)
    for spine in ("top", "right"):
        a.spines[spine].set_visible(False)
    yt = sorted(r["after"][key] for r in rows if r["tight"]); yl = sorted(r["after"][key] for r in rows if not r["tight"])
    if yt and yl:
        mt, ml = yt[len(yt) // 2], yl[len(yl) // 2]
        if abs(mt - ml) < 0.12:  # keep the two labels apart
            mt, ml = min(mt, ml) - 0.06, max(mt, ml) + 0.06
        a.text(1.07, mt, f"1→0 ({n_t})", color=TIGHT, va="center", fontsize=7)
        a.text(1.07, ml, f"0→1 ({n_l})", color=LOOSE, va="center", fontsize=7)
    if j == 0:
        a.set_ylabel("joint shake, 5–25 Hz rms (°)")
fig.tight_layout(pad=0.3)
out = Path(__file__).with_name("figures_v5"); out.mkdir(exist_ok=True)
fig.savefig(out / "fig_robot_knob.pdf"); fig.savefig(out / "fig_robot_knob.png", dpi=200)
print(f"{len(rows)} runs ({sum(r['tight'] for r in rows)} tightening, {sum(not r['tight'] for r in rows)} loosening) -> {out / 'fig_robot_knob.pdf'}")
