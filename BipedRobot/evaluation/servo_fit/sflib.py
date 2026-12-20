"""Shared helpers for the servo fit (12 Nov 2026). Read-only on every project file.

Robot logs: <logs>/robot_runs_1{0,1}nov/policy_run_*/log.csv.
Loop order on the robot (run_policy.control_loop): at loop k the Pi reads all 12 joints (about 4 ms, mid-read about 2 ms after the loop start), reads
the IMU, runs the policy and writes target_k (work_ms after the loop start). So q_{k+1} is sampled about 22 - work_ms (about 11 ms) after target_k
was written. The policy-facing map is target_k -> q_{k+1}; the simulator's matching map is the target applied in step k -> the angle at the end of
step k (20 ms later). Both are used below with y_k = q_{k+1}.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
from scipy.signal import csd, welch

RUN_GLOB = "<logs>/robot_runs_1*nov/policy_run_*/"
JTYPES = ["hip_yaw", "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll"]  # training order, right leg 0-5, left 6-11
GROUPS = {"hip yaw+roll": [0, 2], "hip pitch": [1], "knee": [3], "ankle pitch+roll": [4, 5]}
BANDS = [(1, 3), (3, 6), (6, 9), (9, 12), (12, 15), (15, 20), (20, 24)]
FS = 50.0
DT = 1.0 / FS
RAMP_ROWS = 100      # the action scale ramps over the first 2 s of every run
TAIL_DROP = 25       # last 0.5 s dropped: aborts (tilt, voltage) end the runs


def load_runs(min_rows=300, stages=("hang", "supported")):
    """All usable robot runs: list of dicts with stage, scale, torque limit, policy, T (targets), Q (angles), work_ms, rows used."""
    out = []
    for d in sorted(glob.glob(RUN_GLOB)):
        try:
            s = json.load(open(d + "summary.json"))
        except Exception:
            continue
        if s.get("mock") or s.get("stage") not in stages:
            continue
        p = d + "log.csv"
        if not os.path.exists(p) or os.path.getsize(p) < 1000:
            continue
        X = np.genfromtxt(p, delimiter=",", skip_header=1)
        if X.ndim != 2:
            continue
        cols = s["columns"]
        X = X[RAMP_ROWS:len(X) - TAIL_DROP]
        if len(X) < min_rows:
            continue
        T = X[:, [cols.index(f"target_{j}") for j in range(12)]]
        Q = X[:, [cols.index(f"q_{j}") for j in range(12)]]
        out.append(dict(name=os.path.basename(d.rstrip("/"))[11:], stage=s["stage"], scale=float(s.get("action_scale") or 0), torque=s.get("torque_limit"),
                        policy=os.path.basename(s.get("policy_file") or ""), T=T, Q=Q, work_ms=X[:, cols.index("work_ms")], volts=X[:, cols.index("min_volts")],
                        gyro=X[:, [cols.index(c) for c in ("gyro_x", "gyro_y", "gyro_z")]], n=len(X)))
    return out


def spectra(u, y, nperseg=128):
    """Welch auto and cross spectra of two 1-D signals (linear detrend per segment). Returns f, Suu, Syy, Suy, number of segments."""
    kw = dict(fs=FS, nperseg=nperseg, noverlap=nperseg // 2, detrend="linear")
    f, Suu = welch(u, **kw)
    _, Syy = welch(y, **kw)
    _, Suy = csd(u, y, **kw)
    nseg = max(1, (len(u) - nperseg) // (nperseg // 2) + 1)
    return f, Suu, Syy, Suy, nseg


def pair(T, Q, j):
    """Input target_k and output q_{k+1} for joint j (policy-facing alignment)."""
    return T[:-1, j], Q[1:, j]


def band_mean(f, x, lo, hi):
    m = (f >= lo) & (f < hi)
    return float(np.mean(x[m])) if m.any() else float("nan")


# ---------- parametric model: delay + second order, seen through the 50 Hz loop ----------
def step2(t, wn, zeta):
    """Unit step response of wn^2 / (s^2 + 2 zeta wn s + wn^2), zero for t < 0."""
    t = np.asarray(t, float)
    y = np.zeros_like(t)
    m = t > 0
    tt = t[m]
    if zeta < 1.0 - 1e-6:
        wd = wn * np.sqrt(1 - zeta ** 2)
        y[m] = 1 - np.exp(-zeta * wn * tt) * (np.cos(wd * tt) + zeta / np.sqrt(1 - zeta ** 2) * np.sin(wd * tt))
    elif zeta > 1.0 + 1e-6:
        r = np.sqrt(zeta ** 2 - 1)
        s1, s2 = -wn * (zeta - r), -wn * (zeta + r)
        y[m] = 1 + (s2 * np.exp(s1 * tt) - s1 * np.exp(s2 * tt)) / (s1 - s2)
    else:
        y[m] = 1 - np.exp(-wn * tt) * (1 + wn * tt)
    return y


def model_frf(f, K, wn, zeta, theta, nimp=60):
    """Discrete FRF of u_k -> y_{k+1}: u_k written at t_k and held for one 20 ms step, plant K * second order (wn, zeta) after a pure delay tau,
    y_{k+1} sampled at t_k + Delta. Then h[n] = K (s(nT - theta) - s(nT - theta - T)) with theta = tau - Delta (robot: Delta = 22 ms - work_ms,
    about 11 ms; simulator: Delta = 20 ms, the end of the step)."""
    n = np.arange(nimp)
    tt = n * DT - theta
    h = K * (step2(tt, wn, zeta) - step2(tt - DT, wn, zeta))
    z = np.exp(-2j * np.pi * np.outer(f, n) * DT)
    return z @ h


def fit_frf(f, H, w, x0=(1.0, 2 * np.pi * 9.0, 0.6, 0.02), bounds=((0.5, 2 * np.pi * 2.0, 0.1, -0.035), (1.5, 2 * np.pi * 40.0, 3.0, 0.08)), starts=None):
    """Weighted complex least squares of model_frf to H. Returns K, fn (Hz), zeta, theta (s), cost. starts: list of (K, wn, zeta, theta)."""
    from scipy.optimize import least_squares

    sw = np.sqrt(w)

    def res(p):
        e = (model_frf(f, *p) - H) * sw
        return np.concatenate([e.real, e.imag])
    best = None
    if starts is None:
        starts = [(x0[0], 2 * np.pi * fn0, x0[2], th0) for fn0 in (5.0, 9.0, 14.0) for th0 in (0.0, 0.02, 0.04)]
    lo, hi = np.array(bounds[0]), np.array(bounds[1])
    for st in starts:
        st = np.clip(np.asarray(st, float), lo + 1e-6, hi - 1e-6)
        r = least_squares(res, st, bounds=bounds, max_nfev=200)
        if True:
            if best is None or r.cost < best.cost:
                best = r
    K, wn, zeta, theta = best.x
    return dict(K=float(K), fn=float(wn / 2 / np.pi), zeta=float(zeta), theta=float(theta), cost=float(best.cost))
