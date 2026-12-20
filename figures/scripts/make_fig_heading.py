"""Figure: 60-s walks of the hardware policy (r18bGcaps s11) seen from above, with the heading input it was trained with (gyro summed in the torso
frame; test seeds 9950-9959) and with the heading from the inertial sensor's orientation plus the -4.7 deg set-point offset (new test seeds 9960-9969).
Simulator, robot-like line. Data: heading_estimate_eval.py outputs (hest/). Writes figures_v4/fig_heading_v4.pdf and .png. 27 Nov 2026."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

H = "../../BipedRobot/evaluation/hest"
rows = [(f"{H}/r18bGcaps_s11_sum_9950_robot_off0.json", "Summed yaw rate\n(as trained)"),
        (f"{H}/r18bGcaps_s11_true_9960_robot_off-4.7.json", "Sensor orientation\n($-4.7^\\circ$ offset)")]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5})
fig, ax = plt.subplots(2, 3, figsize=(7.0, 2.9), sharex=True, sharey=True)
for i, (f, name) in enumerate(rows):
    d = json.load(open(f))["settings"]
    for j, u in enumerate(("1", "0.5", "0")):
        a, st = ax[i, j], d[f"u{u}"]
        a.axhline(0, color="#9a9a9a", lw=0.8, ls="--")
        for w in st["walks"]:
            P = np.array(w["path"]); a.plot(P[:, 0], -P[:, 1], lw=0.8, color="#1f5fa8", alpha=0.8)
        a.text(0.02, 0.95, f"{st['median_abs_heading_end']:.1f}$^\\circ$ median, {st['max_abs_heading_end']:.1f}$^\\circ$ max", transform=a.transAxes, va="top", fontsize=7)
        a.set_aspect("equal"); a.set_xlim(-0.1, 6.1); a.set_ylim(-1.6, 1.6); a.grid(alpha=0.25, lw=0.5)
        if i == 0: a.set_title(f"$u={u}$")
        if j == 0: a.set_ylabel(name + "\nright (m)", fontsize=7.5)
        if i == 1: a.set_xlabel("forward (m)")
fig.tight_layout(pad=0.4, h_pad=0.6, w_pad=0.6)
fig.savefig("figures_v4/fig_heading_v4.pdf"); fig.savefig("figures_v4/fig_heading_v4.png", dpi=160); print("written")
