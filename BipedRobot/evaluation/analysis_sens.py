"""17 Nov 2026 (WORKING_RULES 17 Nov 20:05): (a) hypervolume sensitivity to the reference point and the cost normalization, and per-cost fronts;
(b) burstiness as registered in improvements.md 5.2 item 6 (p95 over episodes of the max 100-step window cost / (r (T + 100)), from the saved window means,
stride 10), r17w against c17ep and the others. Reads compare_primary. Read only; prints markdown. Exploratory except (b)'s registered r17w-c17ep contrast."""
import importlib.util, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
s_ = importlib.util.spec_from_file_location("pa", os.path.join(HERE, "primary_analysis.py")); pa = importlib.util.module_from_spec(s_); s_.loader.exec_module(pa)
r, R05 = pa.r, pa.R05
out = []; P = lambda s="": out.append(s)
DIAG = (0, 0.25, 0.5, 0.75, 1)
L = {a: pa.load(a) for a in ("r17w", "c17lagK", "c17wc", "c17ep", "c17lagBmid", "c17lagCtight", "c17lagCmin", "c17pen01", "c17pen03", "c17pen10", "c17plain", "deploylong21mr17wL", "r17wNR", "r17wh")}
plain = L["c17plain"]
PLAIN_C = np.mean([pa.res(plain[s], [1, 1, 1])["cost_per_step"] for s in sorted(plain)], axis=0)


def pts_one(D, s, us):
    o = []
    for u in us:
        x = pa.res(D[s], [u] * 3 if np.isscalar(u) else u)
        if x is not None: o.append((np.array(x["cost_per_step"], float), x["speed"], x["up"]))
    return o


def hv(points, norm, k, ref):
    q = []
    for c, v, up in points:
        if up < 0.9 or v <= 0: continue
        cn = c / norm
        q.append((cn[k] if k is not None else cn.mean(), v))
    q = sorted([p for p in q if p[0] < ref]); best = area = 0.0; cs = [p[0] for p in q] + [ref]
    for i, (c, v) in enumerate(q):
        best = max(best, v); area += best * (cs[i + 1] - c)
    return area


def fronts(norm, k, mult):
    pc = PLAIN_C / norm; ref = mult * (pc[k] if k is not None else pc.mean())
    F = {}
    for name, a in (("Method r17w", "r17w"), ("Conditioned Lagrangian c17lagK", "c17lagK"), ("Weight-conditioned c17wc", "c17wc"), ("Episode budget c17ep", "c17ep"), ("Method 21.6M r17wL", "deploylong21mr17wL")):
        F[name] = np.array([hv(pts_one(L[a], s, DIAG), norm, k, ref) for s in sorted(L[a])])
    for name, arms in (("Specialists (Lagrangian u 0.5, 0.25, 0)", ("c17lagBmid", "c17lagCtight", "c17lagCmin")), ("Fixed penalties", ("c17pen01", "c17pen03", "c17pen10"))):
        F[name] = np.array([hv(sum((pts_one(L[a], s, [1]) for a in arms if s in L[a]), []), norm, k, ref) for s in range(11, 16)])
    return F


CMP = [("Method r17w", "Conditioned Lagrangian c17lagK"), ("Method r17w", "Weight-conditioned c17wc"), ("Method r17w", "Specialists (Lagrangian u 0.5, 0.25, 0)"),
       ("Method 21.6M r17wL", "Specialists (Lagrangian u 0.5, 0.25, 0)"), ("Method r17w", "Episode budget c17ep")]
P("## (a) Hypervolume sensitivity (exploratory)"); P()
P("Each cell: difference in hypervolume, first minus second, with its 95% Welch CI; * marks a CI that excludes 0. Main analysis: normalization r(0.5), mean over the 3 costs, reference 1.1 x plain SAC.")
P(); P("| Normalization, cost | Reference (x plain) | " + " | ".join(f"{a.split(' ')[0]} {a.split(' ')[-1]} - {b.split(' (')[0]}" for a, b in CMP) + " |"); P("|---|---|" + "---|" * len(CMP))
tally = {c: [0, 0] for c in CMP}
for nname, norm in (("r(0.5)", R05), ("plain SAC's cost", PLAIN_C)):
    for kname, k in (("mean of 3", None), ("flight only", 0), ("slip only", 1), ("jshake only", 2)):
        for mult in ((1.0, 1.1, 1.25, 1.5, 2.0) if k is None else (1.1, 1.5)):
            F = fronts(norm, k, mult); cells = []
            for a, b in CMP:
                d, lo, hi = pa.welch_ci(F[a], F[b]); sig = lo > 0 or hi < 0
                tally[(a, b)][0] += sig and d > 0; tally[(a, b)][1] += 1
                cells.append(f"{d:+.4f} ({lo:+.4f}, {hi:+.4f}){'*' if sig else ''}")
            P(f"| {nname}, {kname} | {mult} | " + " | ".join(cells) + " |")
P(); P("Count of cells in which the first is larger with a CI that excludes 0: " + "; ".join(f"{a.split(' ')[-1]} vs {b.split(' (')[0]}: {n} of {m}" for (a, b), (n, m) in tally.items()))
P()
P("## (b) Burstiness (registered metric, improvements.md 5.2 item 6), from the saved 100-step window means (stride 10)"); P()
P("Per seed: p95 over its upright episodes of max over windows of (window cost) / (2 r(u) x 100), worst cost. Below 1 = every saved window within the bucket. Also the shape ratio p95 of (max window mean / episode mean), worst cost (exploratory, scale-free).")
P(); P("| Arm | u | Seeds | Burstiness, mean of seed p95 (range) | Shape ratio, mean of seed p95 |"); P("|---|---|---|---|---|")


def burst(x, u):
    W = np.array(x["window_mean_cost"], float); n_up = len(x["speed_per_walk"])
    if W.shape[1] != n_up * 31 or n_up == 0: return None
    W = W.reshape(3, n_up, 31); rate = r(u)
    b = (W.max(axis=2) / (2 * rate[:, None])).max(axis=0)
    m = W[:, :, [0, 10, 20, 30]].mean(axis=2); shape = np.nanmax(np.where(m > 0, W.max(axis=2) / np.where(m > 0, m, 1), np.nan), axis=0)
    return float(np.percentile(b, 95)), float(np.nanpercentile(shape, 95))


BR = {}
for a in ("r17w", "c17ep", "r17wNR", "r17wh", "c17lagK", "c17wc"):
    for u in (1, 0.5, 0.25, 0):
        v = [burst(pa.res(L[a][s], [u] * 3), [u] * 3) for s in sorted(L[a])]; v = [x for x in v if x]
        BR[(a, u)] = np.array([x[0] for x in v])
        P(f"| {a} | {u} | {len(v)} | {np.mean([x[0] for x in v]):.2f} ({min(x[0] for x in v):.2f}-{max(x[0] for x in v):.2f}) | {np.mean([x[1] for x in v]):.2f} |")
for a, u in (("c17lagBmid", 0.5), ("c17lagCtight", 0.25), ("c17lagCmin", 0.0)):
    v = [burst(pa.res(L[a][s], [1, 1, 1]), [u] * 3) for s in sorted(L[a])]; v = [x for x in v if x]
    P(f"| {a} (judged at its limit's u) | {u} | {len(v)} | {np.mean([x[0] for x in v]):.2f} ({min(x[0] for x in v):.2f}-{max(x[0] for x in v):.2f}) | {np.mean([x[1] for x in v]):.2f} |")
P(); P("Registered contrast, r17w minus c17ep (95% Welch CI): " + "; ".join(f"u {u}: {pa.welch_ci(BR[('r17w', u)], BR[('c17ep', u)])[0]:+.2f} ({pa.welch_ci(BR[('r17w', u)], BR[('c17ep', u)])[1]:+.2f}, {pa.welch_ci(BR[('r17w', u)], BR[('c17ep', u)])[2]:+.2f})" for u in (1, 0.5, 0.25, 0)))
print("\n".join(out))
