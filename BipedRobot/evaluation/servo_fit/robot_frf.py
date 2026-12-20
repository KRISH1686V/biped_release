"""Step 1: the real servo's response, target_k -> q_{k+1}, from the 10-11 Nov policy runs (closed loop, 50 Hz).

Per joint type and stage (hang, supported): pooled H1 = sum Suy / sum Suu over runs and both legs, pooled coherence, and the spread of per-run H1
(median and quartiles over run x leg). A delay + second-order model (sflib.model_frf) is fitted to the pooled H1 and to every run x leg, weighted
by coherence / (1 - coherence) between 0.8 and 20 Hz. Output: ../data/robot_frf.json, ../data/robot_frf.npz.
"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import sflib as L

FMIN, FMAX = 0.8, 20.0


def band_rms(x, lo, hi):
    X = np.fft.rfft(x - x.mean())
    f = np.fft.rfftfreq(len(x), L.DT)
    m = (f >= lo) & (f <= hi)
    return float(np.sqrt((np.abs(X[m]) ** 2).sum() * 2) / len(x))


def main():
    runs = L.load_runs(min_rows=300)
    print(f"{len(runs)} runs: " + ", ".join(f"{k} {sum(r['stage'] == k for r in runs)}" for k in ("hang", "supported")))
    out = {"runs": [{k: r[k] for k in ("name", "stage", "scale", "torque", "policy", "n")} | {"work_ms_median": float(np.median(r["work_ms"]))} for r in runs]}
    npz = {}
    conds = {"hang": lambda r: r["stage"] == "hang", "supported": lambda r: r["stage"] == "supported",
             "hang_s0.3": lambda r: r["stage"] == "hang" and r["scale"] <= 0.31, "hang_s1.0": lambda r: r["stage"] == "hang" and r["scale"] >= 0.99,
             "supp_s0.2-0.4": lambda r: r["stage"] == "supported" and r["scale"] <= 0.41, "supp_s0.45-0.6": lambda r: r["stage"] == "supported" and r["scale"] >= 0.44}
    for cname, sel in conds.items():
        R = [r for r in runs if sel(r)]
        if not R:
            continue
        cres = {"n_runs": len(R), "work_ms_median": float(np.median(np.concatenate([r["work_ms"] for r in R]))), "types": {}}
        for ti, tname in enumerate(L.JTYPES):
            Suu = Syy = Suy = 0.0
            per = []
            amp = []
            for r in R:
                for j in (ti, ti + 6):
                    u, y = L.pair(r["T"], r["Q"], j)
                    if np.std(u) < 1e-4:
                        continue
                    f, a, b, c, ns = L.spectra(u, y)
                    Suu, Syy, Suy = Suu + a * ns, Syy + b * ns, Suy + c * ns
                    per.append(c / np.maximum(a, 1e-20))
                    amp.append(np.degrees(band_rms(u, 5, 25)))
            if not per:
                continue
            H = Suy / np.maximum(Suu, 1e-30)
            H2 = Syy / np.where(np.abs(np.conj(Suy)) > 0, np.conj(Suy), 1e-30)
            coh = np.abs(Suy) ** 2 / np.maximum(Suu * Syy, 1e-30)
            P = np.array(per)
            m = (f >= FMIN) & (f <= FMAX)
            w = np.clip(coh / np.maximum(1 - coh, 1e-3), 0, 50)
            fit = L.fit_frf(f[m], H[m], w[m])
            fits = []
            if cname in ("hang", "supported"):  # per run x leg spread only for the two main conditions
                st = [(fit["K"], 2 * np.pi * fit["fn"], fit["zeta"], fit["theta"]), (1.0, 2 * np.pi * 6.0, 0.7, fit["theta"])]
                for Hr in P:
                    fits.append(L.fit_frf(f[m], Hr[m], w[m], starts=st))
            else:
                fits = [fit]
            q = lambda k: [float(np.percentile([x[k] for x in fits], p)) for p in (25, 50, 75)]
            band = {}
            for lo, hi in L.BANDS:
                g = np.array([L.band_mean(f, np.abs(Hr), lo, hi) for Hr in P])
                band[f"{lo}-{hi}"] = {"gain_pooled": L.band_mean(f, np.abs(H), lo, hi), "gain_H2": L.band_mean(f, np.abs(H2), lo, hi),
                                      "gain_q25": float(np.percentile(g, 25)), "gain_med": float(np.median(g)), "gain_q75": float(np.percentile(g, 75)),
                                      "phase_deg": float(np.degrees(L.band_mean(f, np.unwrap(np.angle(H)), lo, hi))), "coh": L.band_mean(f, coh, lo, hi)}
            cres["types"][tname] = {"n": len(per), "jitter_5_25Hz_deg_med": float(np.median(amp)), "fit_pooled": fit,
                                    "fit_runs_q25_med_q75": {k: q(k) for k in ("K", "fn", "zeta", "theta")}, "bands": band}
            npz[f"{cname}|{tname}|H"] = H
            npz[f"{cname}|{tname}|coh"] = coh
            npz[f"{cname}|{tname}|Hq"] = np.percentile(np.abs(P), [25, 50, 75], axis=0)
            npz["f"] = f
            b = band
            print(f"{cname:15s} {tname:12s} n {len(per):3d} jit {np.median(amp):.2f}deg | " + " ".join(f"{k} {v['gain_pooled']:.2f}({v['coh']:.2f})" for k, v in b.items())
                  + f" | fit K {fit['K']:.2f} fn {fit['fn']:.1f} z {fit['zeta']:.2f} th {fit['theta'] * 1000:.0f}ms | runs fn {q('fn')[1]:.1f} [{q('fn')[0]:.1f},{q('fn')[2]:.1f}]"
                  f" z {q('zeta')[1]:.2f} th {q('theta')[1] * 1000:.0f}", flush=True)
        out[cname] = cres
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "robot_frf.json"), "w"), indent=1)
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "robot_frf.npz"), **npz)


if __name__ == "__main__":
    main()
