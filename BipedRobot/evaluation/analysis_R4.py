"""18 Nov 2026: analyses registered 17 Nov 20:05, 20:39 and 20:50, written before reading their outputs. (1) exact satisfaction and steerable range;
(3) command breadth; (4) burstiness, exact excess form; (F9) replication on fresh test seeds 30000-30099; (F15) exploration noise on 10 seeds; (F8) value bias.
(2) ceiling-matched is in analysis_ceil (run after ceil_eval.sh). Read only; prints markdown."""
import glob, importlib.util, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
s_ = importlib.util.spec_from_file_location("pa", os.path.join(HERE, "primary_analysis.py")); pa = importlib.util.module_from_spec(s_); s_.loader.exec_module(pa)
s_ = importlib.util.spec_from_file_location("ak", os.path.join(HERE, "analysis_K.py")); ak = importlib.util.module_from_spec(s_); s_.loader.exec_module(ak)
r, R05 = pa.r, pa.R05
out = []; P = lambda s="": out.append(s)
DIAG = (1, 0.75, 0.5, 0.25, 0)


def loadd(d, arm, tag=""):
    o = {}
    for f in sorted(glob.glob(f"{HERE}/{d}/deploylong7m{arm}_s[0-9][0-9]{tag}.json") + glob.glob(f"{HERE}/{d}/{arm}_s[0-9][0-9]{tag}.json")):
        x = json.load(open(f)); o[x["seed"]] = x
    return o


def key(u): return ",".join(f"{v:g}" for v in ([u] * 3 if np.isscalar(u) else u))


def ex(d, u_eval, u_judge):
    x = pa.res(d, [u_eval] * 3 if np.isscalar(u_eval) else u_eval)
    return None if x is None or "exact" not in x else x["exact"][key(u_judge)]


def boot(x, n=20000, seed=0):
    g = np.random.default_rng(seed); x = np.asarray(x, float)
    m = [g.choice(x, len(x)).mean() for _ in range(n)]; return np.percentile(m, [2.5, 97.5])


E = {a: loadd("compare_exact", a) for a in ("r17w", "c17ep", "c17lagK", "c17wc", "c17lagBmid", "c17lagCtight", "c17lagCmin", "r17wh", "r17wNR", "deploylong21mr17wL")}
# (1) exact satisfaction
P("## (1) Exact window satisfaction (every window up to 100 steps, every step from 100) against the 2-s-window approximation"); P()
P("| Arm | u | Seeds | Exact window sat. | Approximate (saved windows) | Exact average sat. |"); P("|---|---|---|---|---|---|")
A = pa.load
for a in ("r17w", "deploylong21mr17wL", "c17ep", "c17lagK", "c17wc", "r17wh"):
    for u in DIAG:
        X = [ex(E[a][s], u, u) for s in sorted(E[a])]; X = [x for x in X if x]
        ap = [pa.seedrow(A(a)[s], [u] * 3, r(u))["win"] for s in sorted(E[a]) if s in A(a)]
        P(f"| {a} | {u} | {len(X)} | {pa.pct(np.mean([x['window_ok'] for x in X]))} | {pa.pct(None if None in ap or not ap else np.mean(ap))} | {pa.pct(np.mean([x['average_ok'] for x in X]))} |")
for a, u in (("c17lagBmid", 0.5), ("c17lagCtight", 0.25), ("c17lagCmin", 0)):
    X = [ex(E[a][s], 1, u) for s in sorted(E[a])]
    P(f"| {a} (at its limit) | {u} | {len(X)} | {pa.pct(np.mean([x['window_ok'] for x in X]))} | -- | {pa.pct(np.mean([x['average_ok'] for x in X]))} |")
P()
rng = []
for u in DIAG:
    w = np.mean([ex(E["r17w"][s], u, u)["window_ok"] for s in sorted(E["r17w"])]); up = np.mean([pa.res(E["r17w"][s], [u] * 3)["up"] for s in sorted(E["r17w"])])
    if w >= 0.9 and up >= 0.9: rng.append(u)
P(f"Steerable range of r17w (registered: exact window satisfaction and upright both at least 90%): u in {sorted(rng)} of the evaluated grid.")
P()
# (3) breadth
P("## (3) Command breadth: r17w at 0.08 and 0.12 m/s (registered: one-sided sign-flip, u 0 against u 1, Holm over 3 costs)"); P()
for c in ("0.08", "0.12"):
    D = loadd("compare_exact", "r17w", f"_cmd{c}"); ps = []; lines = []
    for k, nm in enumerate(("flight", "slip", "jshake")):
        hi = np.array([pa.res(D[s], [1, 1, 1])["cost_per_step"][k] for s in sorted(D)]); lo = np.array([pa.res(D[s], [0, 0, 0])["cost_per_step"][k] for s in sorted(D)])
        ps.append(pa.signflip_p(hi - lo)); lines.append((nm, (hi > lo).sum(), len(hi), hi.mean(), lo.mean()))
    order = np.argsort(ps); adj = np.empty(3); run = 0
    for i, j in enumerate(order): run = max(run, min(1, (3 - i) * ps[j])); adj[j] = run
    sp = [np.mean([pa.res(D[s], [u] * 3)["speed"] for s in sorted(D)]) for u in (1, 0.5, 0)]; upm = min(pa.res(D[s], [u] * 3)["up"] for s in sorted(D) for u in (1, 0.5, 0))
    P(f"Command {c}: {len(D)} seeds; speed at u 1 / 0.5 / 0: {sp[0]:.3f} / {sp[1]:.3f} / {sp[2]:.3f}; lowest upright {pa.pct(upm)}. " + "; ".join(f"{nm}: lower at u 0 on {n}/{m} seeds ({h:.3g} -> {l:.3g}), Holm p {adj[k]:.3f}" for k, (nm, n, m, h, l) in enumerate(lines)))
P()
# (4) burstiness, exact excess form
P("## (4) Burstiness, exact excess form: per seed, p95 over episodes of max over windows up to 100 steps of (cost - r T) / B, worst cost (1 = at the allowance)"); P()
P("| u | r17w (10 seeds) | c17ep (5) | r17w minus c17ep (95% Welch CI) |"); P("|---|---|---|---|")
for u in (1, 0.5, 0.25, 0):
    def b(D):
        v = []
        for s in sorted(D):
            m = ex(D[s], u, u)["max_d_over_B"]; m = [max(x) for x in m if x is not None]
            if m: v.append(np.percentile(m, 95))
        return np.array(v)
    bw, be = b(E["r17w"]), b(E["c17ep"]); d, lo, hi = pa.welch_ci(bw, be)
    P(f"| {u} | {bw.mean():.2f} | {be.mean():.2f} | {d:+.2f} ({lo:+.2f}, {hi:+.2f}) |")
P()
# (F9) fresh seeds
F = {a: loadd("compare_fresh", a) for a in ("r17w", "c17lagK", "c17wc", "c17ep", "c17lagBmid", "c17lagCtight", "c17lagCmin", "c17plain")}
P("## (F9) Replication on fresh test seeds 30000-30099"); P()
lohi = []
for k in range(3):
    hi = np.array([pa.res(F["r17w"][s], [1, 1, 1])["cost_per_step"][k] for s in sorted(F["r17w"])]); lo = np.array([pa.res(F["r17w"][s], [0, 0, 0])["cost_per_step"][k] for s in sorted(F["r17w"])])
    lohi.append(((hi > lo).sum(), len(hi), pa.signflip_p(hi - lo)))
P("Steering (u 0 against u 1): " + "; ".join(f"{n} lower on {a}/{b}, p {p:.3f}" for n, (a, b, p) in zip(("flight", "slip", "jshake"), lohi)))
plainF = F["c17plain"]; ref = 1.1 * np.mean([np.mean(pa.seedrow(plainF[s], [1, 1, 1], R05)["c"] / R05) for s in sorted(plainF)])
def fhv(D): return ak.front_hv(D, sorted(D), ref)
def offhv(arms):
    vals = []
    for s in range(11, 16):
        pts = []
        for a in arms:
            if s in F[a]:
                x = pa.seedrow(F[a][s], [1, 1, 1], R05); pts.append((np.mean(x["c"] / R05) if x["up"] > 0 else np.inf, x["speed"], x["up"]))
        pts = sorted([(c, v) for c, v, up in pts if up >= 0.9 and c < ref and v > 0]); best = area = 0.0; cs = [p[0] for p in pts] + [ref]
        for i, (c, v) in enumerate(pts): best = max(best, v); area += best * (cs[i + 1] - c)
        vals.append(area)
    return np.array(vals)
hm = fhv(F["r17w"])
for nm, other in (("c17lagK", fhv(F["c17lagK"])), ("c17wc", fhv(F["c17wc"])), ("c17ep", fhv(F["c17ep"])), ("specialists", offhv(("c17lagBmid", "c17lagCtight", "c17lagCmin")))):
    d, lo, hi = pa.welch_ci(hm, other); P(f"Hypervolume r17w {hm.mean():.4f} minus {nm} {other.mean():.4f}: {d:+.4f} ({lo:+.4f}, {hi:+.4f}){' *' if lo > 0 or hi < 0 else ''}")
for u, sp in ((0.5, "c17lagBmid"), (0.25, "c17lagCtight"), (0.0, "c17lagCmin")):
    Am = [pa.seedrow(F["r17w"][s], [u] * 3, r(u)) for s in sorted(F["r17w"])]; Bs = [pa.seedrow(F[sp][s], [1, 1, 1], r(u)) for s in sorted(F[sp])]
    d, lo, _ = pa.welch_lower([x["speed"] for x in Am], [x["speed"] for x in Bs])
    wa = [ex(F["r17w"][s], u, u)["window_ok"] for s in sorted(F["r17w"])]; wb = [ex(F[sp][s], 1, u)["window_ok"] for s in sorted(F[sp])]
    d2, lo2, _ = pa.welch_lower(np.array(wa) * 100, np.array(wb) * 100)
    P(f"Non-inferiority at u {u} against {sp}: speed {d:+.3f} (lower {lo:+.3f}) {'YES' if lo > -0.01 else 'NO'}; exact window sat. {d2:+.0f} points (lower {lo2:+.0f}) {'YES' if lo2 > -10 else 'NO'}")
PW = {t: loadd("compare_fresh", "c17plainW", t) for t in ("_cmd0.04", "_cmd0.06", "_cmd0.08", "")}
v0 = np.mean([pa.res(F["r17w"][s], [0, 0, 0])["speed"] for s in sorted(F["r17w"])]); mc = np.array([pa.res(F["r17w"][s], [0, 0, 0])["cost_per_step"] for s in sorted(F["r17w"])])
IC = []; inr = 0
for s in sorted(PW[""]):
    pts = sorted([(pa.res(PW[t][s], [1, 1, 1])["speed"], np.array(pa.res(PW[t][s], [1, 1, 1])["cost_per_step"])) for t in PW], key=lambda p: p[0])
    sp_ = np.array([p[0] for p in pts]); C = np.array([p[1] for p in pts]); inr += sp_.min() <= v0 <= sp_.max(); IC.append([np.interp(v0, sp_, C[:, k]) for k in range(3)])
IC = np.array(IC)
from scipy import stats
pp = [stats.ttest_ind(mc[:, k], IC[:, k], equal_var=False, alternative="less").pvalue for k in range(3)]
order = np.argsort(pp); adj = np.empty(3); run = 0
for i, j in enumerate(order): run = max(run, min(1, (3 - i) * pp[j])); adj[j] = run
P(f"Speed-matched control at r17w's u-0 speed {v0:.3f} ({inr}/5 seeds in range): " + "; ".join(f"{n} {100 * (mc[:, k].mean() / IC[:, k].mean() - 1):+.0f}% (Holm p {adj[k]:.4f})" for k, n in enumerate(("flight", "slip", "jshake"))))
P()
# (F15) noise
S_ = loadd("compare_sampled", "r17w"); Dt = E["r17w"]
P("## (F15) Exploration noise, 10 seeds: sampled / deterministic cost (mean of seed ratios, seed-bootstrap 95% CI)"); P()
for u in (1, 0.5, 0):
    cells = []
    for k, nm in enumerate(("flight", "slip", "jshake")):
        rat = [pa.res(S_[s], [u] * 3)["cost_per_step"][k] / pa.res(Dt[s], [u] * 3)["cost_per_step"][k] for s in sorted(S_) if pa.res(Dt[s], [u] * 3)["cost_per_step"][k] > 0]
        lo, hi = boot(rat); cells.append(f"{nm} {np.mean(rat):.2f} ({lo:.2f}-{hi:.2f}, {len(rat)} seeds)")
    sp = np.mean([pa.res(S_[s], [u] * 3)["speed"] for s in sorted(S_)]); up = np.mean([pa.res(S_[s], [u] * 3)["up"] for s in sorted(S_)])
    P(f"u {u}: " + "; ".join(cells) + f"; sampled speed {sp:.3f}, upright {pa.pct(up)}")
P()
# (F8) value bias
VB = [json.load(open(f)) for f in sorted(glob.glob(f"{HERE}/compare_vbias/deploylong7mr17w_s*.json"))]
P(f"## (F8) Value bias, {len(VB)} seeds: critic Q minus realized bootstrapped return (steps 0-399, training conditions)"); P()
gap = {tuple(x["u"]): [] for x in VB[0]["results"]}; rel = {k: [] for k in gap}; G = {k: [] for k in gap}; fl = {k: 0 for k in gap}
for v in VB:
    for x in v["results"]:
        k = tuple(x["u"]); gap[k].append(x["mean_gap"]); rel[k].append(x["rel_gap"]); G[k].append(x["mean_G"]); fl[k] += x["falls"]
for k in gap: P(f"u {k[0]:g}: Q - G {np.mean(gap[k]):+.1f} (mean G {np.mean(G[k]):.1f}; relative {np.mean(rel[k]):+.3f}); falls {fl[k]} of {20 * len(VB)} walks")
d = np.array(gap[(0.0, 0.0, 0.0)]) - np.array(gap[(1.0, 1.0, 1.0)]); lo, hi = boot(d)
dr = np.array(rel[(0.0, 0.0, 0.0)]) - np.array(rel[(1.0, 1.0, 1.0)]); lo2, hi2 = boot(dr)
P(f"Registered contrast, gap at u 0 minus gap at u 1: {d.mean():+.1f} (95% {lo:+.1f}, {hi:+.1f}); relative {dr.mean():+.3f} ({lo2:+.3f}, {hi2:+.3f})")
print("\n".join(out))
