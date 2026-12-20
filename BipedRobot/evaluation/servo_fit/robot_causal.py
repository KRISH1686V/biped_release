"""Closed-loop check of the robot's servo FRF. The policy feeds q back into the target, so the spectral H1 = Suy / Suu mixes the servo G with
the inverse of the policy's feedback (1 / C) wherever q holds motion the target did not cause. A causal model fitted by least squares
(direct prediction-error method) is consistent in closed loop when the noise model is right: FIR (white output noise) and ARX (noise 1 / A).
Here: per run x leg, FIR with 20 taps (0.4 s) and ARX(na 6, nb 20) of y_k = q_{k+1} on u_k = target_k, both high-passed by the same
filter (0.5 Hz, so G is unchanged); their FRFs, band gains and phases are compared with H1. Output ../data/robot_causal.json and .npz.
"""
import json
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import sflib as L

NB, NA = 20, 6
SOS = butter(2, 0.5, "highpass", fs=L.FS, output="sos")


def lagmat(x, n, start):
    return np.column_stack([x[start - i:len(x) - i] for i in range(n)])


def fit_fir(u, y, nb=NB, ridge=1e-6):
    U = lagmat(u, nb, nb)
    Y = y[nb:]
    A = U.T @ U
    b = np.linalg.solve(A + ridge * np.trace(A) / nb * np.eye(nb), U.T @ Y)
    return b, np.zeros(0)


def fit_arx(u, y, nb=NB, na=NA, ridge=1e-6):
    s = max(nb, na + 1)
    U = lagmat(u, nb, s)
    Yl = np.column_stack([y[s - i:len(y) - i] for i in range(1, na + 1)])
    X = np.hstack([U, -Yl])
    A = X.T @ X
    th = np.linalg.solve(A + ridge * np.trace(A) / X.shape[1] * np.eye(X.shape[1]), X.T @ y[s:])
    return th[:nb], th[nb:]


def frf(b, a, f):
    z = np.exp(-2j * np.pi * f * L.DT)
    B = sum(bk * z ** k for k, bk in enumerate(b))
    A = 1 + sum(ak * z ** (k + 1) for k, ak in enumerate(a))
    return B / A


def main():
    runs = L.load_runs(min_rows=300)
    f = np.fft.rfftfreq(128, L.DT)
    out, npz = {}, {"f": f}
    conds = {"hang": lambda r: r["stage"] == "hang", "supported": lambda r: r["stage"] == "supported",
             "hang_s0.3": lambda r: r["stage"] == "hang" and r["scale"] <= 0.31, "hang_s1.0": lambda r: r["stage"] == "hang" and r["scale"] >= 0.99,
             "supp_s0.2-0.4": lambda r: r["stage"] == "supported" and r["scale"] <= 0.41, "supp_s0.45-0.6": lambda r: r["stage"] == "supported" and r["scale"] >= 0.44}
    for cname, sel in conds.items():
        R = [r for r in runs if sel(r)]
        out[cname] = {}
        for ti, tname in enumerate(L.JTYPES):
            G = {"H1": [], "FIR": [], "ARX": []}
            for r in R:
                for j in (ti, ti + 6):
                    u, y = L.pair(r["T"], r["Q"], j)
                    if np.std(u) < 1e-4:
                        continue
                    uh, yh = sosfiltfilt(SOS, u), sosfiltfilt(SOS, y)
                    ff, a, b, c, ns = L.spectra(u, y)
                    G["H1"].append(c / np.maximum(a, 1e-20))
                    G["FIR"].append(frf(*fit_fir(uh, yh), f))
                    G["ARX"].append(frf(*fit_arx(uh, yh), f))
            res = {}
            for k, v in G.items():
                V = np.array(v)
                npz[f"{cname}|{tname}|{k}"] = np.median(np.abs(V), axis=0)
                npz[f"{cname}|{tname}|{k}_q"] = np.percentile(np.abs(V), [25, 75], axis=0)
                ph = np.median(np.unwrap(np.angle(V), axis=1), axis=0)
                npz[f"{cname}|{tname}|{k}_ph"] = ph
                res[k] = {f"{lo}-{hi}": {"gain_med": L.band_mean(f, np.median(np.abs(V), axis=0), lo, hi),
                                         "gain_q25": L.band_mean(f, np.percentile(np.abs(V), 25, axis=0), lo, hi),
                                         "gain_q75": L.band_mean(f, np.percentile(np.abs(V), 75, axis=0), lo, hi),
                                         "phase_deg": float(np.degrees(L.band_mean(f, ph, lo, hi)))} for lo, hi in L.BANDS}
            res["n"] = len(G["H1"])
            out[cname][tname] = res
            print(f"{cname:14s} {tname:12s} n {res['n']:3d} | " + " | ".join(
                k + " " + " ".join(f"{res[k][b]['gain_med']:.2f}" for b in res[k]) for k in ("H1", "FIR", "ARX")), flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "robot_causal.json"), "w"), indent=1)
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "robot_causal.npz"), **npz)


if __name__ == "__main__":
    main()
