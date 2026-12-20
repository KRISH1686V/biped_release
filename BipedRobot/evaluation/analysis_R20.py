"""(R20) Equal-training strict variants, by their rules (WORKING_RULES 22 Nov 09:20).
Arms: r17whL (hard gate, 21.6M steps) and r17wcatL (CaT terminations in the one policy, 21.6M), seeds 11-15, compare_primary/.
(1) Registered non-inferiority at u 0.5, 0.25, 0 against the CaT specialists (seeds 11-15) and the per-limit Lagrangian specialists
    (c17lagBmid, c17lagCtight, c17lagCmin; seeds 11-20): one-sided lower 95% Welch bound, margins 0.01 m/s and 10 points of exact
    window satisfaction. (2) Front at u 0.5, 0.25, 0 against the CaT specialists' three-policy front (paired bootstrap, seeds 11-15),
    area as analysis_R19.py. (3) Steering, u 0 against u 1 per cost: direction on 5/5 seeds (one-sided exact sign-flip, Holm over 3).
Writes results_R20_<date>.md. Written 23 Nov 2026."""
import glob
import json
from datetime import date

import numpy as np
import primary_analysis as pa

R05 = pa.R05
key = lambda u: ",".join(f"{u:g}" for _ in range(3))


def load(arm):
    """Seed -> result dict; takes the file that carries the exact window check (compare_primary or compare_exact)."""
    o = {}
    for d in ("compare_primary", "compare_exact"):
        for f in sorted(glob.glob(f"{d}/{arm}_s[0-9][0-9].json")):
            x = json.load(open(f))
            if x["seed"] in o: continue
            if any(r.get("exact") for r in x["results"] if r["condition"] == "evaluation"): o[x["seed"]] = x
    return o


def exact_sat(d, u_eval, u_lim):
    return 100.0 * pa.res(d, [u_eval] * 3)["exact"][key(u_lim)]["window_ok"]


ARMS = {"r17whL (hard gate, 21.6M)": load("deploylong21mr17wh"), "r17wcatL (CaT in policy, 21.6M)": load("deploylong21mr17wcat")}
CAT = {u: load(a) for u, a in ((0.5, "deploylong7mc17catmid"), (0.25, "deploylong7mc17cattight"), (0.0, "deploylong7mc17catmin"))}
LAG = {u: load(a) for u, a in ((0.5, "deploylong7mc17lagBmid"), (0.25, "deploylong7mc17lagCtight"), (0.0, "deploylong7mc17lagCmin"))}
plain = pa.load("c17plain"); ref = 1.1 * np.mean([np.mean(pa.seedrow(plain[s], [1, 1, 1], R05)["c"] / R05) for s in sorted(plain)])

out = ["## (R20) Equal-training strict variants (21.6M steps), seeds 11-15", ""]
for name, A in ARMS.items():
    S = sorted(A)
    out += [f"### {name}, seeds {S}", ""]
    ps, ln = [], []
    for k, nm in enumerate(("flight", "slip", "jshake")):
        hi = np.array([pa.res(A[s], [1, 1, 1])["cost_per_step"][k] for s in S]); lo = np.array([pa.res(A[s], [0, 0, 0])["cost_per_step"][k] for s in S])
        ps.append(pa.signflip_p(hi - lo)); ln.append((nm, int((hi > lo).sum())))
    out.append("Steering, u 0 against u 1: " + "; ".join(f"{nm} lower on {a}/{len(S)} (p {p:.3f}, Holm {q:.3f})" for (nm, a), p, q in zip(ln, ps, pa.holm(ps))))
    out += ["", "| Limit | Specialist | Seeds (arm / spec.) | Speed arm, spec. | Diff (lower 95%) | Speed NI? | Exact sat. arm, spec. | Diff, points (lower 95%) | Sat. NI? |", "|---|---|---|---|---|---|---|---|---|"]
    for u in (0.5, 0.25, 0.0):
        for sname, SP, seeds in (("CaT", CAT[u], [s for s in sorted(CAT[u]) if 11 <= s <= 15]), ("Lagrangian", LAG[u], sorted(LAG[u]))):
            va = [pa.res(A[s], [u] * 3)["speed"] for s in S]; vb = [pa.res(SP[s], [1, 1, 1])["speed"] for s in seeds]
            wa = [exact_sat(A[s], u, u) for s in S]; wb = [exact_sat(SP[s], 1, u) for s in seeds]
            d1, l1, _ = pa.welch_lower(va, vb); d2, l2, _ = pa.welch_lower(wa, wb)
            out.append(f"| u {u:g} | {sname} | {len(S)} / {len(seeds)} | {np.mean(va):.3f}, {np.mean(vb):.3f} | {d1:+.3f} ({l1:+.3f}) | {'YES' if l1 > -0.01 else 'NO'} | "
                       f"{np.mean(wa):.0f}%, {np.mean(wb):.0f}% | {d2:+.0f} ({l2:+.0f}) | {'YES' if l2 > -10 else 'NO'} |")
    out.append("Upright share at u 0.5 / 0.25 / 0 (mean over seeds): " + " / ".join(f"{100 * np.mean([pa.res(A[s], [u] * 3)['up'] for s in S]):.0f}%" for u in (0.5, 0.25, 0.0)))


def area(pts):  # as analysis_R19.py
    pts = sorted([(c, v) for c, v, up in pts if up >= 0.9 and c < ref and v > 0]); best = a = 0.0; cs = [p[0] for p in pts] + [ref]
    for i, (c, v) in enumerate(pts): best = max(best, v); a += best * (cs[i + 1] - c)
    return a


def pt(d, u):
    x = pa.seedrow(d, u, R05); return (np.mean(x["c"] / R05) if x["up"] > 0 else np.inf, x["speed"], x["up"])


out += ["", "### Front at u 0.5, 0.25, 0 against the CaT specialists (paired bootstrap, seeds 11-15)", ""]
rng = np.random.default_rng(0)
for name, A in ARMS.items():
    S = [s for s in sorted(A) if all(s in CAT[u] for u in CAT)]
    ha = np.array([area([pt(A[s], [u] * 3) for u in (0.5, 0.25, 0.0)]) for s in S])
    hk = np.array([area([pt(CAT[u][s], [1, 1, 1]) for u in (0.5, 0.25, 0.0)]) for s in S])
    d = ha - hk; bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)])
    out.append(f"{name}: {ha.mean():.4f} minus CaT {hk.mean():.4f} = {d.mean():+.4f} (95% CI {np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}), seeds {S}")

open(f"results_R20_{date.today():%Y-%m-%d}.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
