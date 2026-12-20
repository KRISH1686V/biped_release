"""Did the real robot walk straight? Reads run_policy.py result folders (log.csv + summary.json) and reports, per run, the heading change measured by
the IMU gyro (yaw rate summed over the run, deg, left positive) at 5-s marks and at the end. 25 Nov 2026.
The gyro gives turning only, not sideways drift: pair it with the tape line on the floor (see robot_test_24nov/README.md, "Checking straightness").
27 Nov: also the heading from the IMU orientation (log column imu_heading), when the run logged it.
Usage: robot_heading.py RUN_FOLDER [RUN_FOLDER ...]   e.g. robot_heading.py <logs>/robot_runs_28nov/policy_run_*"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

HZ = 50.0
rows = []
for f in sorted(p for a in sys.argv[1:] for p in glob.glob(a)):
    f = Path(f)
    if not (f / "log.csv").exists():
        continue
    s = json.loads((f / "summary.json").read_text()) if (f / "summary.json").exists() else {}
    head = (f / "log.csv").read_text().split("\n", 1)[0].split(",")
    d = np.loadtxt(f / "log.csv", delimiter=",", skiprows=1, ndmin=2)
    if not len(d):
        continue
    yaw = np.degrees(np.cumsum(d[:, head.index("gyro_z")]) / HZ)
    t = d[:, head.index("t_s")]
    imu = np.degrees(d[:, head.index("imu_heading")]) if "imu_heading" in head else None  # runs from 27 Nov on: heading from the IMU orientation
    marks = " ".join(f"{m:g}s:{yaw[np.searchsorted(t, m)]:+.0f}" + (f"/{imu[np.searchsorted(t, m)]:+.0f}" if imu is not None else "") for m in (5, 10, 15, 20, 30, 60) if m <= t[-1])
    rows.append((f.name, s.get("stage", "?"), Path(str(s.get("policy_file", "?"))).name, t[-1], yaw[-1], marks, imu[-1] if imu is not None else None, s.get("heading_input", "")))
print(f"{'run':28s} {'stage':10s} {'policy':26s} {'lasted':>7s} {'gyro sum':>9s} {'IMU':>7s}   at marks, gyro/IMU (deg)   policy's heading input")
for r in rows:
    print(f"{r[0]:28s} {r[1]:10s} {r[2]:26s} {r[3]:6.1f}s {r[4]:+8.1f} {'' if r[6] is None else f'{r[6]:+7.1f}':>7s}   {r[5]}   {r[7]}")
print("\nThe IMU column is the heading from the IMU's orientation (runs from 27 Nov on). Gyro sum and IMU should agree when the robot is not rocking much;")
print("while it walks the gyro sum drifts (simulator: up to 28 deg in 60 s). A large, steady gap at rest would mean the IMU's own heading drifts.")
print("\nRule of thumb: within about +-15 deg after 20 s counts as straight (the simulator's straight policy: 2-12 deg; the earlier policy: 35-150 deg).")
