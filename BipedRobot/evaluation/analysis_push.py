"""Push robustness (WORKING_RULES 18 Nov 18:15 and 20:24): upright share with the arm's training pushes (3 N every 125 steps), 100 walks per seed,
method (r17w) against each baseline at the same setting, Welch over seeds (exploratory). Prediction: r17w at least as upright as every baseline
(difference above -2 points). Also speed and tilt under pushes, descriptive. Writes results_push_<date>.md. 18 Nov 2026."""
import glob
import json
import sys
from datetime import date

import numpy as np
from scipy import stats

D = "compare_push"
U = {"1": (1.0, 1.0, 1.0), "0.5": (0.5, 0.5, 0.5), "0.25": (0.25, 0.25, 0.25), "0": (0.0, 0.0, 0.0)}


def load(arm, tag=""):
    out = {}
    for f in sorted(glob.glob(f"{D}/deploylong7m{arm}_s*{tag}.json")):
        if not tag and f.endswith("_u025.json"):
            continue
        d = json.load(open(f))
        for r in d["results"]:
            out.setdefault(tuple(float(x) for x in r["u"]), {})[d["seed"]] = r
    return out


r17w = load("r17w")
for k, v in load("r17w", "_u025").items():
    r17w.setdefault(k, {}).update(v)
PAIRS = [("c17plain", "1", "1"), ("c17lagBmid", "1", "0.5"), ("c17lagCtight", "1", "0.25"), ("c17lagCmin", "1", "0")]
for arm in ("c17lagK", "c17wc", "c17ep"):
    PAIRS += [(arm, u, u) for u in ("1", "0.5", "0")]

lines = [f"# Push robustness, {date.today():%d %b %Y}", "", "Protocol: compare_eval.py --push (the arm's own training pushes, 3 N every 125 steps), 100 walks per seed, test seeds 10000-10099, command 0.1 m/s.",
         "Rule (18 Nov 18:15, addition 20:24): upright share, r17w against each baseline at the same setting, Welch over seeds, exploratory. Prediction: r17w at least as upright as every baseline (difference above -2 points).", "",
         "## r17w under pushes", "", "| u | seeds | upright (mean, min) | speed m/s | tilt p95 deg |", "|---|---|---|---|---|"]
for u in ("1", "0.5", "0.25", "0"):
    rs = r17w.get(U[u], {})
    if not rs:
        lines.append(f"| {u} | 0 | pending | | |")
        continue
    up = np.array([r["up"] for r in rs.values()])
    lines.append(f"| {u} | {len(rs)} | {100 * up.mean():.1f}%, {100 * up.min():.0f}% | {np.mean([r['speed'] for r in rs.values()]):.3f} | {np.mean([r['tilt_p95_deg'] for r in rs.values()]):.1f} |")
lines += ["", "## Method against each baseline at the same setting", "",
          "| baseline | its setting | r17w at u | n (base, r17w) | baseline upright | r17w upright | r17w minus baseline (points) | Welch p | above -2 points | baseline speed | r17w speed |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
held, judged = 0, 0
for arm, ub, um in PAIRS:
    b = load(arm).get(U[ub], {})
    m = r17w.get(U[um], {})
    if not b or not m:
        lines.append(f"| {arm} | u {ub} | {um} | {len(b)}, {len(m)} | pending | | | | | | |")
        continue
    ub_ = np.array([r["up"] for r in b.values()]) * 100
    um_ = np.array([r["up"] for r in m.values()]) * 100
    diff = um_.mean() - ub_.mean()
    p = stats.ttest_ind(um_, ub_, equal_var=False).pvalue if (ub_.std() > 0 or um_.std() > 0) else 1.0
    ok = diff > -2.0
    held += ok
    judged += 1
    lines.append(f"| {arm} | u {ub} | {um} | {len(b)}, {len(m)} | {ub_.mean():.1f}% | {um_.mean():.1f}% | {diff:+.1f} | {p:.3g} | {'yes' if ok else 'NO'} | "
                 f"{np.mean([r['speed'] for r in b.values()]):.3f} | {np.mean([r['speed'] for r in m.values()]):.3f} |")
lines += ["", f"Prediction (difference above -2 points for every baseline): held on {held} of {judged} comparisons judged so far."]
out = f"results_push_{date.today():%Y-%m-%d}.md"
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
print("wrote", out, file=sys.stderr)
