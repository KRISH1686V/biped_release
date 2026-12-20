"""(R19) r17wcat by its rules (WORKING_RULES 20 Nov): (1) steering, u 0 against u 1, one-sided exact sign-flip, Holm over 3; (2) at u 0.5, 0.25, 0
against r17w on the same seeds: exact window satisfaction and speed, two-sided exact sign-flip, Holm over the 3 limits per metric; (3) front at
u 0.5, 0.25, 0 against the three CaT specialists (paired bootstrap, as analysis_R6.py). Writes results_R19_<date>.md. Written 21 Nov 2026."""
import glob
import json
from datetime import date

import numpy as np
import primary_analysis as pa

R05 = pa.R05
key = lambda u: ",".join(f"{u:g}" for _ in range(3))


def loadx(d, a):
    o = {}
    for f in glob.glob(f"{d}/deploylong7m{a}_s[0-9][0-9].json"):
        x = json.load(open(f)); o[x["seed"]] = x
    return o


def two_sided(d):
    d = np.asarray(d, float)
    return min(1.0, 2 * min(pa.signflip_p(d), pa.signflip_p(-d)))


C, W, M = loadx("compare_primary", "r17wcat"), loadx("compare_exact", "r17w"), pa.load("r17w")
CAT = {u: loadx("compare_primary", a) for u, a in ((0.5, "c17catmid"), (0.25, "c17cattight"), (0.0, "c17catmin"))}
plain = pa.load("c17plain"); ref = 1.1 * np.mean([np.mean(pa.seedrow(plain[s], [1, 1, 1], R05)["c"] / R05) for s in sorted(plain)])
S = sorted(C)
out = [f"## (R19) r17wcat, one policy with CaT terminations, seeds {S}", ""]
ps, ln = [], []
for k, nm in enumerate(("flight", "slip", "jshake")):
    hi = np.array([pa.res(C[s], [1, 1, 1])["cost_per_step"][k] for s in S]); lo = np.array([pa.res(C[s], [0, 0, 0])["cost_per_step"][k] for s in S])
    p = pa.signflip_p(hi - lo); ps.append(p); ln.append((nm, int((hi > lo).sum()), p))
out.append("(1) Steering, u 0 against u 1: " + "; ".join(f"{nm} lower on {a}/{len(S)}, p {p:.3f}, Holm {q:.3f}" for (nm, a, p), q in zip(ln, pa.holm(ps))))
out += ["", "(2) Against r17w on the same seeds", "", "| u | r17wcat upright | r17wcat speed | r17w speed | diff (Holm p) | r17wcat exact sat. | r17w exact sat. | diff, points (Holm p) | CaT specialist speed / sat. |", "|---|---|---|---|---|---|---|---|---|"]
rows, pv, pw = [], [], []
for u in (0.5, 0.25, 0.0):
    c = [pa.res(C[s], [u] * 3) for s in S]; w = [pa.res(W[s], [u] * 3) for s in S]; k = [pa.res(CAT[u][s], [1, 1, 1]) for s in S]
    vc, vw = np.array([x["speed"] for x in c]), np.array([x["speed"] for x in w])
    sc, sw = np.array([x["exact"][key(u)]["window_ok"] for x in c]) * 100, np.array([x["exact"][key(u)]["window_ok"] for x in w]) * 100
    rows.append((u, np.mean([x["up"] for x in c]), vc, vw, sc, sw, np.mean([x["speed"] for x in k]), 100 * np.mean([x["exact"][key(u)]["window_ok"] for x in k])))
    pv.append(two_sided(vc - vw)); pw.append(two_sided(sc - sw))
for (u, up, vc, vw, sc, sw, ks, kw), a, b in zip(rows, pa.holm(pv), pa.holm(pw)):
    out.append(f"| {u:g} | {100*up:.0f}% | {vc.mean():.3f} | {vw.mean():.3f} | {vc.mean()-vw.mean():+.3f} ({a:.3f}) | {sc.mean():.0f}% | {sw.mean():.0f}% | {sc.mean()-sw.mean():+.0f} ({b:.3f}) | {ks:.3f} / {kw:.0f}% |")
for (u, up, vc, vw, sc, sw, ks, kw) in rows:
    out.append(f"u {u:g}: r17wcat meets the limit more often than r17w on {int((sc > sw).sum())}/{len(S)} seeds (ties {int((sc == sw).sum())}); slower on {int((vc < vw).sum())}/{len(S)}")


def area(pts):
    pts = sorted([(c, v) for c, v, up in pts if up >= 0.9 and c < ref and v > 0]); best = a = 0.0; cs = [p[0] for p in pts] + [ref]
    for i, (c, v) in enumerate(pts): best = max(best, v); a += best * (cs[i + 1] - c)
    return a


def pt(d, u):
    x = pa.seedrow(d, u, R05); return (np.mean(x["c"] / R05) if x["up"] > 0 else np.inf, x["speed"], x["up"])


hc = np.array([area([pt(C[s], [u] * 3) for u in (0.5, 0.25, 0.0)]) for s in S])
hk = np.array([area([pt(CAT[u][s], [1, 1, 1]) for u in (0.5, 0.25, 0.0)]) for s in S])
hm = np.array([area([pt(M[s], [u] * 3) for u in (0.5, 0.25, 0.0)]) for s in S])
d = hc - hk; rng = np.random.default_rng(0); bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)])
d2 = hc - hm; bs2 = np.array([d2[rng.integers(0, len(d2), len(d2))].mean() for _ in range(20000)])
out += ["", f"(3) Front at u 0.5, 0.25, 0: r17wcat {hc.mean():.4f} minus CaT specialists {hk.mean():.4f} = {d.mean():+.4f} (paired bootstrap 95% CI {np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f})",
        f"Not registered, for reading: r17wcat minus r17w (same seeds) {d2.mean():+.4f} ({np.percentile(bs2, 2.5):+.4f}, {np.percentile(bs2, 97.5):+.4f})"]
rl = [min(r["up"] for r in C[s]["results"] if r["condition"] == "robot-like") for s in S]
out.append(f"Robot-like line, lowest upright share per seed: {[round(x, 2) for x in rl]}")
open(f"results_R19_{date.today():%Y-%m-%d}.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
