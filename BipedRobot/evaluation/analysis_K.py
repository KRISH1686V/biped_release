"""Analysis registered in WORKING_RULES 15 Nov 2026 (conditioned Lagrangian c17lagK, equal steps r17wL), written before any of their results.
Same quantities and tests as primary_analysis.py (imported from it). Prints markdown. Read only."""
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("pa", os.path.join(HERE, "primary_analysis.py"))
pa = importlib.util.module_from_spec(spec); spec.loader.exec_module(pa)
r, R05 = pa.r, pa.R05
SPEC = {0.5: "c17lagBmid", 0.25: "c17lagCtight", 0.0: "c17lagCmin"}


def rows(D, u, rate):
    return [x for x in (pa.seedrow(D[s], u, rate) for s in sorted(D)) if x]


def ni_line(P, label, A, B, u):
    sa, sb = [x["speed"] for x in A], [x["speed"] for x in B]
    wa, wb = [x["win"] for x in A], [x["win"] for x in B]
    d1, lo1, _ = pa.welch_lower(sa, sb)
    if None in wa or None in wb:
        d2 = lo2 = None
    else:
        d2, lo2, _ = pa.welch_lower(np.array(wa) * 100, np.array(wb) * 100)
    P(f"| u {u} | {label} | {len(A)} / {len(B)} | {np.mean(sa):.3f}, {np.mean(sb):.3f} | {d1:+.3f} ({lo1:+.3f}) | {'YES' if lo1 > -0.01 else 'NO'} | "
      f"{pa.pct(np.mean(wa) if None not in wa else None)}, {pa.pct(np.mean(wb) if None not in wb else None)} | {('%+.0f (%+.0f)' % (d2, lo2)) if d2 is not None else '–'} | "
      f"{'–' if lo2 is None else ('YES' if lo2 > -10 else 'NO')} |")


def front_hv(D, seeds, ref):
    out = []
    for s in seeds:
        pts = []
        for u in (0, 0.25, 0.5, 0.75, 1):
            x = pa.seedrow(D[s], [u] * 3, R05)
            pts.append((np.mean(x["c"] / R05) if x["up"] > 0 else np.inf, x["speed"], x["up"]))
        pts = sorted([(c, v) for c, v, up in pts if up >= 0.9 and c < ref and v > 0])
        best, area, cs = 0.0, 0.0, [p[0] for p in pts] + [ref]
        for i, (c, v) in enumerate(pts):
            best = max(best, v); area += best * (cs[i + 1] - c)
        out.append(area)
    return np.array(out)


def main():
    out = []; P = lambda s="": out.append(s)
    M, K, W = pa.load("r17w"), pa.load("c17lagK"), pa.load("deploylong21mr17wL")
    plain = pa.load("c17plain")
    ref = 1.1 * np.mean([np.mean(pa.seedrow(plain[s], [1, 1, 1], R05)["c"] / R05) for s in sorted(plain)])
    for name, D in (("c17lagK (conditioned Lagrangian)", K), ("r17wL (method, 21.6M steps)", W)):
        P(f"## {name}: summary ({len(D)} seeds with results)"); P()
        if not D:
            P("No results yet."); P(); continue
        P("| Setting | Seeds | Upright (min) | Speed (sd) | Flight | Slip | Shake | Window sat. | Average sat. |"); P("|---|---|---|---|---|---|---|---|---|")
        for u in (1, 0.75, 0.5, 0.25, 0):
            X = rows(D, [u] * 3, r(u)); up = np.array([x["up"] for x in X]); sp = np.array([x["speed"] for x in X]); C = np.array([x["c"] for x in X]) / R05
            ws, av = [x["win"] for x in X], [x["avg"] for x in X]
            P(f"| u {u} | {len(X)} | {pa.pct(up.mean())} ({pa.pct(up.min())}) | {sp.mean():.3f} ({sp.std(ddof=1) if len(sp) > 1 else float('nan'):.3f}) | {np.nanmean(C[:, 0]):.2f} | "
              f"{np.nanmean(C[:, 1]):.2f} | {np.nanmean(C[:, 2]):.2f} | {pa.pct(None if None in ws else np.mean(ws))} | {pa.pct(None if None in av else np.mean(av))} |")
        P()
        lo_hi = []
        for k in range(3):
            hi = [pa.res(D[s], [1, 1, 1])["cost_per_step"][k] for s in sorted(D)]; lo = [pa.res(D[s], [0, 0, 0])["cost_per_step"][k] for s in sorted(D)]
            dif = np.array(hi) - np.array(lo); lo_hi.append(((dif > 0).sum(), len(dif), pa.signflip_p(dif)))
        P("Steering, u 0 against u 1 (seeds lower / seeds, one-sided sign-flip p): " + "; ".join(f"{n}: {a} / {b}, p {p:.3f}" for n, (a, b, p) in zip(("flight", "slip", "jshake"), lo_hi)))
        P()
    if K:
        P("## A1. Method (r17w, 7.2M) against the conditioned Lagrangian, both at the same u (registered non-inferiority test)"); P()
        P("| Limit | Comparison | Seeds | Speed: method, other | Diff (lower 95%) | Speed non-inferior? | Window sat.: method, other | Diff (lower) | Sat. non-inferior? |"); P("|---|---|---|---|---|---|---|---|---|")
        for u in (0.5, 0.25, 0.0):
            ni_line(P, "r17w v c17lagK", rows(M, [u] * 3, r(u)), rows(K, [u] * 3, r(u)), u)
        P(); P("## A2. Hypervolume per seed-front (diagonal sweep), two-sided 95% Welch CI"); P()
        hm, hk = front_hv(M, sorted(M), ref), front_hv(K, sorted(K), ref)
        d, lo, hi = pa.welch_ci(hm, hk)
        P(f"Method {hm.mean():.4f} ({len(hm)} seeds), conditioned Lagrangian {hk.mean():.4f} ({len(hk)} seeds: {', '.join('%.4f' % x for x in hk)}); method minus conditioned {d:+.4f} ({lo:+.4f}, {hi:+.4f}). Reference cost {ref:.3f}.")
        P(); P("## A3. Price of conditioning: one policy at u against the per-limit specialist at the same limit (diff = one policy minus specialist, 95% Welch CI)"); P()
        P("| Limit | Specialist | Conditioned Lagrangian: speed diff, window sat. diff (points) | Method: speed diff, window sat. diff (points) |"); P("|---|---|---|---|")
        for u, sp_arm in SPEC.items():
            S = rows(pa.load(sp_arm), [1, 1, 1], r(u)); cells = []
            for D in (K, M):
                A = rows(D, [u] * 3, r(u))
                a = pa.welch_ci([x["speed"] for x in A], [x["speed"] for x in S]); b = pa.welch_ci(np.array([x["win"] for x in A]) * 100, np.array([x["win"] for x in S]) * 100)
                cells.append(f"{a[0]:+.3f} ({a[1]:+.3f}, {a[2]:+.3f}); {b[0]:+.0f} ({b[1]:+.0f}, {b[2]:+.0f})")
            P(f"| u {u} | {sp_arm} | {cells[0]} | {cells[1]} |")
    if W:
        P(); P("## B1. Equal steps: r17wL (21.6M) against the per-limit specialists (registered non-inferiority test)"); P()
        P("| Limit | Comparison | Seeds | Speed: r17wL, specialist | Diff (lower 95%) | Speed non-inferior? | Window sat. | Diff (lower) | Sat. non-inferior? |"); P("|---|---|---|---|---|---|---|---|---|")
        for u, sp_arm in SPEC.items():
            ni_line(P, f"r17wL v {sp_arm}", rows(W, [u] * 3, r(u)), rows(pa.load(sp_arm), [1, 1, 1], r(u)), u)
        P(); P("## B2. r17wL against r17w (7.2M) at u 0.5, two-sided 95% Welch CI"); P()
        A, B = rows(W, [0.5] * 3, r(0.5)), rows(M, [0.5] * 3, r(0.5))
        d, lo, hi = pa.welch_ci([x["speed"] for x in A], [x["speed"] for x in B])
        P(f"Speed {np.mean([x['speed'] for x in A]):.3f} against {np.mean([x['speed'] for x in B]):.3f}: {d:+.3f} ({lo:+.3f}, {hi:+.3f}).")
        hw = front_hv(W, sorted(W), ref); hm = front_hv(M, sorted(M), ref); d, lo, hi = pa.welch_ci(hw, hm)
        P(f"Hypervolume r17wL {hw.mean():.4f} against r17w {hm.mean():.4f}: {d:+.4f} ({lo:+.4f}, {hi:+.4f}).")
    print("\n".join(out))


if __name__ == "__main__":
    main()
