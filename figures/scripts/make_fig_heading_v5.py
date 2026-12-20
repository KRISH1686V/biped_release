"""Figure (v5): 60-s walks of the hardware policy (r18bGcaps s11) seen from above on the robot-like simulator line.
Row 1: training heading input (gyro summed in torso frame; seeds 9950-9959).
Row 2: IMU orientation heading with single -4.7 deg offset (seeds 9960-9969).
Row 3: IMU orientation heading with per-knob offsets (-3.6, -2.1, -2.6 deg; unseen seeds 9970-9979).
Writes figures_v5/fig_heading_v5.pdf and figures_v5/fig_heading_v5.png."""
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

H = "../../BipedRobot/evaluation/hest"
PER_U = "../../BipedRobot/evaluation/hest/results_imu_per_u_9970.json"

rows = [
    (f"{H}/r18bGcaps_s11_sum_9950_robot_off0.json", "Summed yaw rate\n(as trained)"),
    (f"{H}/r18bGcaps_s11_true_9960_robot_off-4.7.json", "Sensor orientation\n($-4.7^\\circ$ single offset)"),
    (PER_U, "Sensor orientation\n(per-knob offset)"),
]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5})
fig, ax = plt.subplots(3, 3, figsize=(7.0, 4.15), sharex=True, sharey=True)
for i, (f, name) in enumerate(rows):
    d = json.load(open(f))["settings"]
    for j, u in enumerate(("1", "0.5", "0")):
        a, st = ax[i, j], d[f"u{u}"]
        a.axhline(0, color="#9a9a9a", lw=0.8, ls="--")
        for w in st["walks"]:
            P = np.array(w["path"])
            a.plot(P[:, 0], -P[:, 1], lw=0.8, color="#1f5fa8", alpha=0.8)
        med_y = float(np.median(np.abs([w["side_end"] for w in st["walks"] if w.get("fell_at_s") is None])))
        a.text(
            0.02,
            0.95,
            f"{st['median_abs_heading_end']:.1f}$^\\circ$ yaw, {med_y:.2f} m |y|",
            transform=a.transAxes,
            va="top",
            fontsize=6.8,
        )
        a.set_aspect("equal")
        a.set_xlim(-0.1, 6.1)
        a.set_ylim(-1.6, 1.6)
        a.grid(alpha=0.25, lw=0.5)
        if i == 0:
            a.set_title(f"$u={u}$")
        if j == 0:
            a.set_ylabel(name + "\nright (m)", fontsize=7.3)
        if i == 2:
            a.set_xlabel("forward (m)")

fig.tight_layout(pad=0.4, h_pad=0.55, w_pad=0.6)
fig.savefig("figures_v5/fig_heading_v5.pdf")
fig.savefig("figures_v5/fig_heading_v5.png", dpi=180)
print("written figures_v5/fig_heading_v5.pdf and .png")
