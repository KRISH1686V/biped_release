"""Round 3 analysis as registered in WORKING_RULES 16 Nov 22:08 (written 17 Nov after the last round-3 evaluation, before reading its outputs).
(B) c17wc, the weight-conditioned penalty: as analysis_K.py for c17lagK (summary per u, steering, non-inferiority lines, hypervolume difference with a Welch 95% CI,
    plus the bootstrap 95% CI the registration names). (C) c17plainW, the speed-matched control: per seed, each cost interpolated linearly in speed across its four
    commands at the method's mean speed at u 0; one-sided Welch (method lower), Holm over the three costs. (D) r17wh at 5 seeds: summary and steering as primary_results.
Read only; prints markdown."""
import importlib.util, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
def mod(n):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, n + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
pa, ak = mod("primary_analysis"), mod("analysis_K")
r, R05 = pa.r, pa.R05
out = []; P = lambda s="": out.append(s)


def summary(name, D):
    P(f"## {name}: summary ({len(D)} seeds: {sorted(D)})"); P()
    P("| Setting | Seeds | Upright (min) | Speed (sd) | Flight | Slip | Shake | Window sat. | Average sat. |"); P("|---|---|---|---|---|---|---|---|---|")
    for u in (1, 0.75, 0.5, 0.25, 0):
        X = ak.rows(D, [u] * 3, r(u)); up = np.array([x["up"] for x in X]); sp = np.array([x["speed"] for x in X]); C = np.array([x["c"] for x in X]) / R05
        ws, av = [x["win"] for x in X], [x["avg"] for x in X]
        P(f"| u {u} | {len(X)} | {pa.pct(up.mean())} ({pa.pct(up.min())}) | {sp.mean():.3f} ({sp.std(ddof=1):.3f}) | {np.nanmean(C[:, 0]):.2f} | {np.nanmean(C[:, 1]):.2f} | "
          f"{np.nanmean(C[:, 2]):.2f} | {pa.pct(None if None in ws else np.mean(ws))} | {pa.pct(None if None in av else np.mean(av))} |")
    P()
    lo_hi = []
    for k in range(3):
        hi = [pa.res(D[s], [1, 1, 1])["cost_per_step"][k] for s in sorted(D)]; lo = [pa.res(D[s], [0, 0, 0])["cost_per_step"][k] for s in sorted(D)]
        dif = np.array(hi) - np.array(lo); lo_hi.append(((dif > 0).sum(), len(dif), pa.signflip_p(dif)))
    P("Steering, u 0 against u 1 (seeds lower / seeds, one-sided sign-flip p): " + "; ".join(f"{n}: {a} / {b}, p {p:.3f}" for n, (a, b, p) in zip(("flight", "slip", "jshake"), lo_hi)))
    P()


def boot_ci(a, b, n=20000, seed=0):
    g = np.random.default_rng(seed); a, b = np.asarray(a), np.asarray(b)
    d = [g.choice(a, len(a)).mean() - g.choice(b, len(b)).mean() for _ in range(n)]
    return np.percentile(d, [2.5, 97.5])


M, WC, PW, PL, H, K = pa.load("r17w"), pa.load("c17wc"), pa.load("c17plainW"), pa.load("c17plain"), pa.load("r17wh"), pa.load("c17lagK")
plain = PL
ref = 1.1 * np.mean([np.mean(pa.seedrow(plain[s], [1, 1, 1], R05)["c"] / R05) for s in sorted(plain)])

# (B)
summary("B. c17wc (weight-conditioned penalty, 0.3 / r(u))", WC)
P("### B1. Method (r17w, 10 seeds) against c17wc at the same u (non-inferiority lines, as A1 for c17lagK)"); P()
P("| Limit | Comparison | Seeds | Speed: method, other | Diff (lower 95%) | Speed non-inferior? | Window sat.: method, other | Diff (lower) | Sat. non-inferior? |"); P("|---|---|---|---|---|---|---|---|---|")
for u in (0.5, 0.25, 0.0):
    ak.ni_line(P, "r17w v c17wc", ak.rows(M, [u] * 3, r(u)), ak.rows(WC, [u] * 3, r(u)), u)
P(); P("### B2. Hypervolume per seed-front (diagonal sweep; reference speed 0 and cost 1.1 x plain SAC, as analysis_K)"); P()
hm, hw, hk = ak.front_hv(M, sorted(M), ref), ak.front_hv(WC, sorted(WC), ref), ak.front_hv(K, sorted(K), ref)
d, lo, hi = pa.welch_ci(hm, hw); b = boot_ci(hm, hw)
P(f"Method {hm.mean():.4f} ({len(hm)} seeds); c17wc {hw.mean():.4f} ({len(hw)} seeds: {', '.join('%.4f' % x for x in hw)}); method minus c17wc {d:+.4f}, Welch 95% ({lo:+.4f}, {hi:+.4f}), bootstrap 95% ({b[0]:+.4f}, {b[1]:+.4f}).")
d2, lo2, hi2 = pa.welch_ci(hw, hk)
P(f"For reference (not registered): c17wc minus c17lagK {d2:+.4f} ({lo2:+.4f}, {hi2:+.4f}); c17lagK {hk.mean():.4f}. Reference cost {ref:.3f}.")
P()

# (C)
P("## C. c17plainW (plain SAC, commands 0.03-0.12): speed-matched control"); P()
P("| Seed | Upright at 0.04 / 0.06 / 0.08 / 0.1 | Speed at 0.04 / 0.06 / 0.08 / 0.1 |"); P("|---|---|---|")
v0 = np.mean([pa.res(M[s], [0, 0, 0])["speed"] for s in sorted(M)])
mc = np.array([pa.res(M[s], [0, 0, 0])["cost_per_step"] for s in sorted(M)])
interp = []
for s in sorted(PW):
    pts = []
    for tag in ("_cmd0.04", "_cmd0.06", "_cmd0.08", ""):
        d_ = pa.load("c17plainW", tag).get(s)
        x = pa.res(d_, [1, 1, 1]); pts.append((x["speed"], np.array(x["cost_per_step"]), x["up"]))
    pts.sort(key=lambda p: p[0]); sp = np.array([p[0] for p in pts]); C = np.array([p[1] for p in pts])
    P(f"| {s} | {' / '.join(pa.pct(p[2]) for p in sorted(pts, key=lambda p: p[0]))} | {' / '.join('%.3f' % p[0] for p in pts)} |")
    inside = sp.min() <= v0 <= sp.max()
    interp.append((np.array([np.interp(v0, sp, C[:, k]) for k in range(3)]), inside))
P(); IC = np.array([x[0] for x in interp])
P(f"Method at u 0: mean speed {v0:.3f} m/s over {len(M)} seeds. Interpolation inside each seed's measured speed range: {sum(x[1] for x in interp)} of {len(interp)} seeds.")
P(); P("| Cost | Method at u 0 (10 seeds) | c17plainW at the same speed (5 seeds) | Method minus control | One-sided p (method lower) | Holm-adjusted p | Method lower? |"); P("|---|---|---|---|---|---|---|")
from scipy import stats
ps = []
for k in range(3):
    t = stats.ttest_ind(mc[:, k], IC[:, k], equal_var=False, alternative="less"); ps.append(t.pvalue)
order = np.argsort(ps); adj = np.empty(3); run = 0.0
for i, j in enumerate(order):
    run = max(run, min(1.0, (3 - i) * ps[j])); adj[j] = run
for k, n in enumerate(("flight", "slip", "jshake")):
    P(f"| {n} | {mc[:, k].mean():.3g} | {IC[:, k].mean():.3g} | {mc[:, k].mean() - IC[:, k].mean():+.3g} ({100 * (mc[:, k].mean() / IC[:, k].mean() - 1):+.0f}%) | {ps[k]:.4f} | {adj[k]:.4f} | {'YES' if adj[k] < 0.05 else 'no'} |")
P()
Pn = [pa.res(PW[s], [1, 1, 1]) for s in sorted(PW)]; Po = [pa.res(PL[s], [1, 1, 1]) for s in sorted(PL)]
P(f"At command 0.1: c17plainW speed {np.mean([x['speed'] for x in Pn]):.3f}, upright {pa.pct(np.mean([x['up'] for x in Pn]))}; c17plain (0.08-0.12 training) {np.mean([x['speed'] for x in Po]):.3f}, upright {pa.pct(np.mean([x['up'] for x in Po]))}.")
P()

# (D)
summary("D. r17wh (hard overdraft)", H)
P("### D1. r17wh against r17w (soft overdraft) at the same u, two-sided 95% Welch CI (descriptive)"); P()
P("| u | Speed r17wh, r17w | Diff (CI) | Window sat. r17wh, r17w |"); P("|---|---|---|---|")
for u in (1, 0.5, 0.25, 0):
    A, B = ak.rows(H, [u] * 3, r(u)), ak.rows(M, [u] * 3, r(u)); d, lo, hi = pa.welch_ci([x["speed"] for x in A], [x["speed"] for x in B])
    wa, wb = [x["win"] for x in A], [x["win"] for x in B]
    P(f"| {u} | {np.mean([x['speed'] for x in A]):.3f}, {np.mean([x['speed'] for x in B]):.3f} | {d:+.3f} ({lo:+.3f}, {hi:+.3f}) | {pa.pct(None if None in wa else np.mean(wa))}, {pa.pct(None if None in wb else np.mean(wb))} |")
print("\n".join(out))
