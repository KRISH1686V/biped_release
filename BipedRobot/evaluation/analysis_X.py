from pathlib import Path
"""Extra seeds, by their registered rules (WORKING_RULES 23 Nov 08:16; rules of LV 18 Nov 18:06, F6 17 Nov, W 17 Nov, CaT 18 Nov 20:22). Written 24 Nov 2026.
(CaT10) c17catmid / c17cattight / c17catmin, seeds 11-20, against r17w at the same u, paired: speed and exact window satisfaction (two-sided exact
        sign-flip, Holm over the 3 limits per metric), collapse rule, three-policy front against r17w's (paired bootstrap), and the registered
        non-inferiority test of r17w against CaT (one-sided lower 95% Welch bound, margins 0.01 m/s and 10 points), 10 / 10 seeds.
(LV5)   r17wLV against c17epLV at u 0.5, 0.25, 0, seeds 11-15: registered burstiness and exact excess form (Welch), hypervolume.
(F6b)   r17wNG seeds 11-15: walking rule and steering (one-sided sign-flip, Holm over 3).
(W5)    r17wW50 and r17wW200 seeds 11-15: steering, hypervolume against r17w (Welch).
Writes results_extra_<date>.md. Reuses the definitions of analysis_R6.py (copied so that importing does not rerun that script)."""
import glob
import json
from datetime import date

import numpy as np
import analysis_K as ak
import primary_analysis as pa

R05, r = pa.R05, pa.r
RUNS = str(Path(__file__).resolve().parents[1] / "runs")
key = lambda u: ",".join(f"{u:g}" for _ in range(3))
out = []
P = lambda s="": out.append(s)


def loadd(d, arm):
    o = {}
    for f in sorted(glob.glob(f"{d}/deploylong7m{arm}_s[0-9][0-9].json")):
        x = json.load(open(f)); o[x["seed"]] = x
    return o


def two_sided(d):
    d = np.asarray(d, float)
    return min(1.0, 2 * min(pa.signflip_p(d), pa.signflip_p(-d)))


def tail_len(name, last=1_000_000):
    rows = [json.loads(l) for l in open(f"{RUNS}/{name}.log") if l.startswith("{\"steps\"")]
    end = rows[-1]["steps"]
    v = [x["ep_len_mean"] for x in rows if x["steps"] > end - last and x.get("ep_len_mean") is not None]
    return float(np.mean(v))


def burst(x, u):
    W = np.array(x["window_mean_cost"], float); n_up = len(x["speed_per_walk"])
    if W.shape[1] != n_up * 31 or n_up == 0: return None
    W = W.reshape(3, n_up, 31); rate = pa.r(u)
    return float(np.percentile((W.max(axis=2) / (2 * rate[:, None])).max(axis=0), 95))


def front_area(pts, ref):
    pts = sorted([(c, v) for c, v, up in pts if up >= 0.9 and c < ref and v > 0]); best = area = 0.0; cs = [p[0] for p in pts] + [ref]
    for i, (c, v) in enumerate(pts): best = max(best, v); area += best * (cs[i + 1] - c)
    return area


def pt(d, u):
    x = pa.seedrow(d, u, R05); return (np.mean(x["c"] / R05) if x["up"] > 0 else np.inf, x["speed"], x["up"])


def steering(D, name):
    S = sorted(D); ps, ln = [], []
    for k, nm in enumerate(("flight", "slip", "jshake")):
        hi = np.array([pa.res(D[s], [1, 1, 1])["cost_per_step"][k] for s in S]); lo = np.array([pa.res(D[s], [0, 0, 0])["cost_per_step"][k] for s in S])
        ps.append(pa.signflip_p(hi - lo)); ln.append((nm, int((hi > lo).sum())))
    P(f"{name} steering, u 0 against u 1 ({len(S)} seeds): " + "; ".join(f"{nm} lower on {a}/{len(S)} (p {p:.3f}, Holm {q:.3f})" for (nm, a), p, q in zip(ln, ps, pa.holm(ps))))


M = pa.load("r17w"); EX = loadd("compare_exact", "r17w"); plain = pa.load("c17plain")
ref = 1.1 * np.mean([np.mean(pa.seedrow(plain[s], [1, 1, 1], R05)["c"] / R05) for s in sorted(plain)])
hm10 = ak.front_hv(M, sorted(M), ref)

# ---------------- CaT10 ----------------
ARM = {0.5: "c17catmid", 0.25: "c17cattight", 0.0: "c17catmin"}
CAT = {u: pa.load(a) for u, a in ARM.items()}
S = sorted(set.intersection(*[set(CAT[u]) for u in CAT], set(EX)))
P(f"## (CaT10) Constraints-as-Terminations specialists against r17w, seeds {S[0]}-{S[-1]} ({len(S)} paired)"); P()
P("| limit u | CaT upright | CaT speed | r17w speed | speed diff (Holm p) | CaT exact sat. | r17w exact sat. | sat. diff, points (Holm p) | train length last 1M, min |")
P("|---|---|---|---|---|---|---|---|---|")
rows, pv, pw = [], [], []
for u in (0.5, 0.25, 0.0):
    cs = [pa.res(CAT[u][s], [1, 1, 1]) for s in S]; ms = [pa.res(EX[s], [u] * 3) for s in S]
    vc, vm = np.array([x["speed"] for x in cs]), np.array([x["speed"] for x in ms])
    wc = np.array([x["exact"][key(u)]["window_ok"] for x in cs]) * 100; wm = np.array([x["exact"][key(u)]["window_ok"] for x in ms]) * 100
    L = [tail_len(f"fast_deploylong7m{ARM[u]}_20261102_seed{s}") for s in S]
    rows.append((u, cs, vc, vm, wc, wm, L)); pv.append(two_sided(vc - vm)); pw.append(two_sided(wc - wm))
for (u, cs, vc, vm, wc, wm, L), a, b in zip(rows, pa.holm(pv), pa.holm(pw)):
    P(f"| {u:g} | {100*np.mean([x['up'] for x in cs]):.0f}% | {vc.mean():.3f} | {vm.mean():.3f} | {vc.mean()-vm.mean():+.3f} ({a:.3f}) | {wc.mean():.0f}% | {wm.mean():.0f}% | {wc.mean()-wm.mean():+.0f} ({b:.3f}) | {min(L):.0f} |")
P()
for (u, cs, vc, vm, wc, wm, L) in rows:
    P(f"u {u:g}: CaT faster on {int((vc > vm).sum())}/{len(S)}; CaT meets the limit more often on {int((wc > wm).sum())}/{len(S)} (ties {int((wc == wm).sum())}); collapsed (last-1M length < 450): {sum(1 for x in L if x < 450)}/{len(S)}")
P(); P("Registered non-inferiority, r17w against CaT (one-sided lower 95% Welch bound; margins 0.01 m/s and 10 points):"); P()
P("| limit u | speed diff (lower bound) | speed NI? | sat. diff, points (lower bound) | sat. NI? |"); P("|---|---|---|---|---|")
for (u, cs, vc, vm, wc, wm, L) in rows:
    d1, l1, _ = pa.welch_lower(vm, vc); d2, l2, _ = pa.welch_lower(wm, wc)
    P(f"| {u:g} | {d1:+.3f} ({l1:+.3f}) | {'YES' if l1 > -0.01 else 'NO'} | {d2:+.0f} ({l2:+.0f}) | {'YES' if l2 > -10 else 'NO'} |")
hc = np.array([front_area([pt(CAT[u][s], [1, 1, 1]) for u in (0.5, 0.25, 0.0)], ref) for s in S])
hm = np.array([front_area([pt(M[s], [u] * 3) for u in (0.5, 0.25, 0.0)], ref) for s in S])
d = hm - hc; rng = np.random.default_rng(0); bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)])
P(); P(f"Front at u 0.5, 0.25, 0: r17w {hm.mean():.4f} minus CaT specialists {hc.mean():.4f} = {d.mean():+.4f} (paired bootstrap 95% CI {np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}); r17w larger on {int((d > 0).sum())}/{len(S)} seeds")
P()

# ---------------- LV5 ----------------
LW, LE = pa.load("r17wLV"), pa.load("c17epLV")
P(f"## (LV5) Levels visible: r17wLV against c17epLV, seeds {sorted(LW)} / {sorted(LE)}"); P()
P("| u | burstiness r17wLV | c17epLV | diff (Welch CI) | exact excess r17wLV | c17epLV | diff (Welch CI) | speed r17wLV / c17epLV | exact sat. r17wLV / c17epLV |")
P("|---|---|---|---|---|---|---|---|---|")
for u in (0.5, 0.25, 0.0):
    bb = lambda D: np.array([v for v in (burst(pa.res(D[s], [u] * 3), [u] * 3) for s in sorted(D)) if v is not None])
    def ee(D):
        v = []
        for s in sorted(D):
            m = [max(x) for x in pa.res(D[s], [u] * 3)["exact"][key(u)]["max_d_over_B"] if x is not None]
            if m: v.append(np.percentile(m, 95))
        return np.array(v)
    b1, b2, e1, e2 = bb(LW), bb(LE), ee(LW), ee(LE)
    d1, l1, h1 = pa.welch_ci(b1, b2); d2, l2, h2 = pa.welch_ci(e1, e2)
    sp = lambda D: np.mean([pa.res(D[s], [u] * 3)["speed"] for s in sorted(D)]); sw = lambda D: 100 * np.mean([pa.res(D[s], [u] * 3)["exact"][key(u)]["window_ok"] for s in sorted(D)])
    P(f"| {u:g} | {b1.mean():.2f} | {b2.mean():.2f} | {d1:+.2f} ({l1:+.2f}, {h1:+.2f}) | {e1.mean():.2f} | {e2.mean():.2f} | {d2:+.2f} ({l2:+.2f}, {h2:+.2f}) | {sp(LW):.3f} / {sp(LE):.3f} | {sw(LW):.0f}% / {sw(LE):.0f}% |")
h1_, h2_ = ak.front_hv(LW, sorted(LW), ref), ak.front_hv(LE, sorted(LE), ref); dd, lo, hi = pa.welch_ci(h1_, h2_)
P(f"Hypervolume r17wLV {h1_.mean():.4f} minus c17epLV {h2_.mean():.4f}: {dd:+.4f} (Welch CI {lo:+.4f}, {hi:+.4f}). For reading: r17w (levels hidden, 10 seeds) {hm10.mean():.4f}.")
P()

# ---------------- F6b ----------------
NG = pa.load("r17wNG")
P(f"## (F6b) r17wNG, no gait reference, seeds {sorted(NG)}"); P()
walking = []
for s in sorted(NG):
    L = tail_len(f"fast_deploylong7mr17wNG_20261102_seed{s}")
    x1, x0 = pa.res(NG[s], [1, 1, 1]), pa.res(NG[s], [0, 0, 0])
    w = L >= 450 and x1["up"] >= 0.9; walking.append(w)
    P(f"seed {s}: last-1M length {L:.0f}, upright u1 {100*x1['up']:.0f}% u0 {100*x0['up']:.0f}%, speed u1 {x1['speed']:.3f} u0 {x0['speed']:.3f}; walks (rule): {w}; "
      f"slip {x1['cost_per_step'][1]:.4f} -> {x0['cost_per_step'][1]:.4f} ({'lower' if x0['cost_per_step'][1] < x1['cost_per_step'][1] else 'NOT lower'}), "
      f"jshake {x1['cost_per_step'][2]:.2e} -> {x0['cost_per_step'][2]:.2e} ({'lower' if x0['cost_per_step'][2] < x1['cost_per_step'][2] else 'NOT lower'})")
P(f"Walking seeds by the rule: {sum(walking)}/{len(walking)}"); steering(NG, "r17wNG"); P()

# ---------------- W5 ----------------
P("## (W5) Window sensitivity, seeds 11-15"); P()
for arm in ("r17wW50", "r17wW200"):
    D = pa.load(arm); steering(D, arm)
    h = ak.front_hv(D, sorted(D), ref); dd, lo, hi = pa.welch_ci(hm10, h)
    sat = [100 * np.mean([pa.res(D[s], [u] * 3)["exact"][key(u)]["window_ok"] for s in sorted(D)]) for u in (0.5, 0.25, 0.0)]
    P(f"{arm}: speed u1 / u0 {np.mean([pa.res(D[s], [1]*3)['speed'] for s in sorted(D)]):.3f} / {np.mean([pa.res(D[s], [0]*3)['speed'] for s in sorted(D)]):.3f}; "
      f"exact sat. of its own window at u 0.5 / 0.25 / 0: {sat[0]:.0f} / {sat[1]:.0f} / {sat[2]:.0f}%; hypervolume r17w (10 seeds) minus {arm}: {dd:+.4f} (Welch CI {lo:+.4f}, {hi:+.4f})")

open(f"results_extra_{date.today():%Y-%m-%d}.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
