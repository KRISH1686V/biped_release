"""(F16) r17wNC: r17w without command relabeling (budgets still relabeled), seeds 11-15. Rules (WORKING_RULES 17 Nov): the primary steering test
(one-sided exact sign-flip, u 0 against u 1, Holm over the three costs) and the hypervolume against r17w (Welch). Prediction: it steers; its front is
smaller (CI excludes 0). Written 19 Nov 2026."""
import numpy as np
import primary_analysis as pa
import analysis_K as ak
from analysis_K import R05

M, N, plain = pa.load("r17w"), pa.load("r17wNC"), pa.load("c17plain")
ref = 1.1 * np.mean([np.mean(pa.seedrow(plain[s], [1, 1, 1], R05)["c"] / R05) for s in sorted(plain)])
out = ["## (F16) r17wNC, no command relabeling (seeds " + ", ".join(map(str, sorted(N))) + ")", ""]
for u in (1, 0.5, 0.25, 0):
    rs = [pa.res(N[s], [u] * 3) for s in sorted(N)]; ms = [pa.res(M[s], [u] * 3) for s in sorted(M)]
    out.append(f"u {u}: speed {np.mean([r['speed'] for r in rs]):.3f} (r17w {np.mean([r['speed'] for r in ms]):.3f}), upright {100*np.mean([r['up'] for r in rs]):.0f}%, costs {np.round(np.mean([r['cost_per_step'] for r in rs], axis=0), 6).tolist()}")
ps, lines = [], []
for k, nm in enumerate(("flight", "slip", "jshake")):
    hi = np.array([pa.res(N[s], [1, 1, 1])["cost_per_step"][k] for s in sorted(N)]); lo = np.array([pa.res(N[s], [0, 0, 0])["cost_per_step"][k] for s in sorted(N)])
    p = pa.signflip_p(hi - lo); ps.append(p); lines.append((nm, int((hi > lo).sum()), len(hi), p))
adj = pa.holm(ps)
out.append("Steering (u 0 against u 1, one-sided exact sign-flip, Holm over 3): " + "; ".join(f"{nm} lower on {a}/{b}, p {p:.3f}, Holm {q:.3f}" for (nm, a, b, p), q in zip(lines, adj)))
hm, hn = ak.front_hv(M, sorted(M), ref), ak.front_hv(N, sorted(N), ref)
d, lo, hi = pa.welch_ci(hm, hn)
out.append(f"Hypervolume r17w ({len(hm)} seeds) {hm.mean():.4f} minus r17wNC ({len(hn)} seeds) {hn.mean():.4f}: {d:+.4f} (95% CI {lo:+.4f}, {hi:+.4f})")
open("results_NC_2026-11-19.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
