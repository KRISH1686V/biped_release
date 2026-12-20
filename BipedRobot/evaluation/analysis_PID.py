from pathlib import Path
"""Round-4 results by their registered rules (WORKING_RULES 18 Nov 18:06, 20:22; 19 Nov 02:5x). Written 20 Nov 2026.
(CaT) c17catmid / c17cattight / c17catmin against r17w at the same u, seeds 11-15 paired: speed and exact window satisfaction, exact sign-flip
      (two-sided, from the one-sided helper), Holm over the three limits per metric; collapse rule from the training logs; hypervolume of the three
      CaT specialists' front against r17w's front at u 0.5, 0.25, 0 (paired bootstrap over seeds).
(SAUTE) c17sauteLV: steering (one-sided sign-flip, u 0 against u 1, Holm over 3) and hypervolume r17w minus c17sauteLV (Welch).
(LV) r17wLV against c17epLV at u 0.5, 0.25, 0: registered burstiness (p95 of max saved-window cost / 2r) and exact excess form (Welch, 3 seeds), hypervolume.
(F6) r17wNG: walks (training episode length >= 450 over the last 1M, >= 90% upright) and steering, descriptive at 3 seeds."""
import json
import numpy as np
import primary_analysis as pa
import analysis_K as ak
import glob


def loadd(d, arm, tag=""):  # as analysis_R4.py (copied so that importing does not rerun that script)
    o = {}
    for f in sorted(glob.glob(f"{d}/deploylong7m{arm}_s[0-9][0-9]{tag}.json") + glob.glob(f"{d}/{arm}_s[0-9][0-9]{tag}.json")):
        x = json.load(open(f)); o[x["seed"]] = x
    return o


def burst(x, u):  # as analysis_sens.py (copied for the same reason)
    W = np.array(x["window_mean_cost"], float); n_up = len(x["speed_per_walk"])
    if W.shape[1] != n_up * 31 or n_up == 0: return None
    W = W.reshape(3, n_up, 31); rate = pa.r(u)
    b = (W.max(axis=2) / (2 * rate[:, None])).max(axis=0)
    return float(np.percentile(b, 95)), None

R05, r = pa.R05, pa.r
RUNS = str(Path(__file__).resolve().parents[1] / "runs")
out = []
P = lambda s="": out.append(s)
key = lambda u: ",".join(f"{u:g}" for _ in range(3))
S = [11, 12, 13, 14, 15]


def two_sided(d):
    d = np.asarray(d, float)
    return min(1.0, 2 * min(pa.signflip_p(d), pa.signflip_p(-d)))


def tail_len(name, seed, last=1_000_000):
    rows = [json.loads(l) for l in open(f"{RUNS}/{name}.log") if l.startswith("{\"steps\"")]
    if not rows: return None
    end = rows[-1]["steps"]
    v = [x["ep_len_mean"] for x in rows if x["steps"] > end - last and x.get("ep_len_mean") is not None]
    return float(np.mean(v)) if v else None


M = pa.load("r17w"); EX = loadd("compare_exact", "r17w"); plain = pa.load("c17plain")
ref = 1.1 * np.mean([np.mean(pa.seedrow(plain[s], [1, 1, 1], R05)["c"] / R05) for s in sorted(plain)])
CAT = {u: pa.load(a) for u, a in ((0.5, "c17pidmid"), (0.25, "c17pidtight"), (0.0, "c17pidmin"))}
ARM = {0.5: "c17pidmid", 0.25: "c17pidtight", 0.0: "c17pidmin"}

P("## (PID) PID Lagrangian, one policy per limit, seeds 11-15"); P()
P("| limit u | PID upright | PID speed | r17w speed | speed diff (Holm p) | PID exact window sat. | r17w exact window sat. | sat. diff, points (Holm p) | train ep. length, last 1M (min) |")
P("|---|---|---|---|---|---|---|---|---|")
rows, ps_v, ps_w = [], [], []
for u in (0.5, 0.25, 0.0):
    C = CAT[u]
    cs = [pa.res(C[s], [1, 1, 1]) for s in S]
    ms = [pa.res(EX[s], [u] * 3) for s in S]
    vc, vm = np.array([x["speed"] for x in cs]), np.array([x["speed"] for x in ms])
    wc = np.array([x["exact"][key(u)]["window_ok"] for x in cs]) * 100
    wm = np.array([x["exact"][key(u)]["window_ok"] for x in ms]) * 100
    L = [tail_len(f"fast_deploylong7m{ARM[u]}_20261102_seed{s}", s) for s in S]
    rows.append((u, np.mean([x["up"] for x in cs]), vc, vm, wc, wm, L, min(x["up"] for x in cs)))
    ps_v.append(two_sided(vc - vm)); ps_w.append(two_sided(wc - wm))
hv_, hw_ = pa.holm(ps_v), pa.holm(ps_w)
for (u, up, vc, vm, wc, wm, L, upmin), pv, pw in zip(rows, hv_, hw_):
    P(f"| {u:g} | {100*up:.0f}% (min {100*upmin:.0f}%) | {vc.mean():.3f} | {vm.mean():.3f} | {vc.mean()-vm.mean():+.3f} ({pv:.3f}) | {wc.mean():.0f}% | {wm.mean():.0f}% | {wc.mean()-wm.mean():+.0f} ({pw:.3f}) | {np.mean(L):.0f} ({min(L):.0f}) |")
P()
P("Note: with five paired seeds the smallest two-sided exact sign-flip p is 0.0625, so no single comparison can pass Holm at 0.05; read the direction on 5/5.")
for (u, up, vc, vm, wc, wm, L, upmin) in rows:
    P(f"u {u:g}: PID faster on {int((vc > vm).sum())}/5 seeds; PID meets the limit more often on {int((wc > wm).sum())}/5 (ties {int((wc == wm).sum())}); collapsed seeds (last-1M length < 450): {sum(1 for x in L if x < 450)}/5")


def front_area(pts):
    pts = sorted([(c, v) for c, v, up in pts if up >= 0.9 and c < ref and v > 0]); best = area = 0.0; cs = [p[0] for p in pts] + [ref]
    for i, (c, v) in enumerate(pts): best = max(best, v); area += best * (cs[i + 1] - c)
    return area


hc, hm = [], []
for s in S:
    pc = []
    for u in (0.5, 0.25, 0.0):
        x = pa.seedrow(CAT[u][s], [1, 1, 1], R05); pc.append((np.mean(x["c"] / R05) if x["up"] > 0 else np.inf, x["speed"], x["up"]))
    pm = []
    for u in (0.5, 0.25, 0.0):
        x = pa.seedrow(M[s], [u] * 3, R05); pm.append((np.mean(x["c"] / R05) if x["up"] > 0 else np.inf, x["speed"], x["up"]))
    hc.append(front_area(pc)); hm.append(front_area(pm))
hc, hm = np.array(hc), np.array(hm); d = hm - hc
rng = np.random.default_rng(0); bs = np.array([d[rng.integers(0, 5, 5)].mean() for _ in range(20000)])
P(f"Hypervolume (front at u 0.5, 0.25, 0, normalized by r(0.5), reference {ref:.3f}): r17w {hm.mean():.4f} minus PID specialists {hc.mean():.4f} = {d.mean():+.4f} (paired bootstrap 95% CI {np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}); r17w larger on {int((d > 0).sum())}/5 seeds")
P()

open("results_PID_2026-11-22.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
