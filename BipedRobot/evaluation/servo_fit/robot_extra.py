"""Step 1, continued: compact parametric model per joint type and the nonlinear parts, from the robot logs only.

1. Delay + second-order model (sflib.model_frf) fitted to every run x leg ARX FRF (robot_causal.fit_arx), 0.8-15 Hz, uniform weight; median and
   quartiles of K, fn, zeta, theta (policy-facing delay), the physical delay tau = theta + (22 ms - work_ms), and the -3 dB bandwidth of the
   continuous part. Hanging at 30% and supported, per joint type and per requested group.
2. Hysteresis (deadband + Coulomb friction / stiffness): least squares of e_k = q_{k+1} - target_k on [1, target speed, sign(target speed)] using
   samples with |target speed| > 0.05 rad/s, both low-passed at 3 Hz; 2 x the sign coefficient is the hysteresis width.
3. Amplitude dependence (saturation): per run x leg, 6-12 Hz ARX gain against the 5-25 Hz rms of the target; Spearman rho per joint type.
4. Speeds: 99th percentile of |q dot| (central difference of q) per run.
Output ../data/robot_extra.json
"""
import json
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.stats import spearmanr

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import sflib as L  # noqa: E402
from robot_causal import fit_arx, frf  # noqa: E402

SOS_HP = butter(2, 0.5, "highpass", fs=L.FS, output="sos")
SOS_LP = butter(2, 3.0, "lowpass", fs=L.FS, output="sos")
F = np.fft.rfftfreq(128, L.DT)


def bw3db(K, fn, zeta):
    w = np.linspace(0.1, 60.0, 6000)
    s = 2j * np.pi * w
    wn = 2 * np.pi * fn
    g = np.abs(wn ** 2 / (s ** 2 + 2 * zeta * wn * s + wn ** 2))
    i = np.argmax(g < 1 / np.sqrt(2))
    return float(w[i]) if g[i] < 1 / np.sqrt(2) else float("nan")


def band_rms(x, lo, hi):
    X = np.fft.rfft(x - x.mean())
    f = np.fft.rfftfreq(len(x), L.DT)
    m = (f >= lo) & (f <= hi)
    return float(np.sqrt((np.abs(X[m]) ** 2).sum() * 2) / len(x))


def main():
    runs = L.load_runs(min_rows=300)
    out = {}
    conds = {"hang_s0.3": lambda r: r["stage"] == "hang" and r["scale"] <= 0.31, "hang_s1.0": lambda r: r["stage"] == "hang" and r["scale"] >= 0.99,
             "supported": lambda r: r["stage"] == "supported"}
    m = (F >= 0.8) & (F <= 15.0)
    for cname, sel in conds.items():
        R = [r for r in runs if sel(r)]
        out[cname] = {}
        per_type = {}
        for ti, t in enumerate(L.JTYPES):
            fits, hyst, amp, g612, lagc = [], [], [], [], []
            for r in R:
                delta = 0.022 - np.median(r["work_ms"]) / 1000.0
                for j in (ti, ti + 6):
                    u, y = L.pair(r["T"], r["Q"], j)
                    if np.std(u) < 1e-4:
                        continue
                    G = frf(*fit_arx(sosfiltfilt(SOS_HP, u), sosfiltfilt(SOS_HP, y)), F)
                    p = L.fit_frf(F[m], G[m], np.ones(m.sum()), bounds=((0.5, 2 * np.pi * 2.0, 0.2, -0.035), (1.5, 2 * np.pi * 40.0, 3.0, 0.08)),
                                  starts=[(1.0, 2 * np.pi * 9.0, 0.8, 0.0), (1.0, 2 * np.pi * 15.0, 1.5, 0.01), (1.0, 2 * np.pi * 6.0, 0.6, -0.01)])
                    p["tau"] = p["theta"] + delta
                    p["bw3db"] = bw3db(p["K"], p["fn"], p["zeta"])
                    fits.append(p)
                    g612.append(L.band_mean(F, np.abs(G), 6, 12))
                    amp.append(np.degrees(band_rms(u, 5, 25)))
                    ul, yl = sosfiltfilt(SOS_LP, u), sosfiltfilt(SOS_LP, y)
                    v = np.gradient(ul, L.DT)
                    k = np.abs(v) > 0.05
                    if k.sum() > 50:
                        X = np.column_stack([np.ones(k.sum()), v[k], np.sign(v[k])])
                        c = np.linalg.lstsq(X, (yl - ul)[k], rcond=None)[0]
                        hyst.append(2 * np.degrees(c[2]))
                        lagc.append(-c[1] * 1000.0)
            if not fits:
                continue
            q = lambda key: [float(np.nanpercentile([x[key] for x in fits], p)) for p in (25, 50, 75)]
            rho = spearmanr(amp, g612) if len(amp) > 4 else None
            per_type[t] = fits
            out[cname][t] = {"n": len(fits), **{k: q(k) for k in ("K", "fn", "zeta", "theta", "tau", "bw3db")},
                             "hysteresis_deg_q25_med_q75": [float(np.percentile(hyst, p)) for p in (25, 50, 75)] if hyst else None,
                             "lowfreq_lag_ms_med": float(np.median(lagc)) if lagc else None,
                             "amp_5_25Hz_deg_med": float(np.median(amp)), "gain_6_12Hz_med": float(np.median(g612)),
                             "spearman_amp_vs_gain": [float(rho.correlation), float(rho.pvalue)] if rho is not None else None,
                             "amp_gain_pairs": [[float(a), float(g)] for a, g in zip(amp, g612)]}
            o = out[cname][t]
            print(f"{cname:10s} {t:12s} n {o['n']:3d} K {o['K'][1]:.2f} fn {o['fn'][1]:.1f} [{o['fn'][0]:.1f},{o['fn'][2]:.1f}] z {o['zeta'][1]:.2f} [{o['zeta'][0]:.2f},{o['zeta'][2]:.2f}]"
                  f" theta {o['theta'][1] * 1000:.0f} tau {o['tau'][1] * 1000:.0f} [{o['tau'][0] * 1000:.0f},{o['tau'][2] * 1000:.0f}] ms bw {o['bw3db'][1]:.1f} Hz"
                  f" | hyst {o['hysteresis_deg_q25_med_q75'][1] if o['hysteresis_deg_q25_med_q75'] else float('nan'):.2f} deg | amp {o['amp_5_25Hz_deg_med']:.2f} deg"
                  f" rho {o['spearman_amp_vs_gain'][0] if o['spearman_amp_vs_gain'] else float('nan'):+.2f}", flush=True)
        for g, idx in L.GROUPS.items():
            fits = [p for i in idx for p in per_type.get(L.JTYPES[i], [])]
            if fits:
                out[cname]["group " + g] = {k: [float(np.nanpercentile([x[k] for x in fits], p)) for p in (25, 50, 75)] for k in ("K", "fn", "zeta", "theta", "tau", "bw3db")}
                out[cname]["group " + g]["n"] = len(fits)
    # speeds and saturation
    sp = []
    for r in runs:
        qd = np.gradient(r["Q"], L.DT, axis=0)
        sp.append({"name": r["name"], "stage": r["stage"], "scale": r["scale"], "torque": r["torque"], "qd_p99_rad_s": float(np.percentile(np.abs(qd), 99)),
                   "share_over_2_rad_s": float(np.mean(np.abs(qd) > 2.0)), "volts_min": float(np.min(r["volts"])), "volts_med": float(np.median(r["volts"]))})
    out["speeds"] = sp
    for st in ("hang", "supported"):
        for lo, hi in ((0, 0.31), (0.39, 0.61), (0.99, 1.01)):
            s = [x for x in sp if x["stage"] == st and lo <= x["scale"] <= hi]
            if s:
                print(f"speeds {st:9s} scale {lo}-{hi}: runs {len(s)} |qd| p99 median {np.median([x['qd_p99_rad_s'] for x in s]):.2f} rad/s, share > 2 rad/s "
                      f"{np.median([x['share_over_2_rad_s'] for x in s]) * 100:.2f}%, volts min {min(x['volts_min'] for x in s):.1f}")
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "robot_extra.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
