"""Judge (GEN), or (GEN2) with argument gen2, by the rules registered on 27 Nov (WORKING_RULES): per condition and cost, steering holds if the cost is lower at u 0 than at u 1 on at least
9 of 10 seeds (one-sided exact sign test, ties count as not lower), Holm-adjusted over the 13 changed conditions x 3 costs; the walk holds if upright is at
least 90% at both u (mean over seeds). Reads general/<arm>_s<seed>_<cond>.json. Writes general/summary.json. 27 Nov 2026."""
import json
import os
from math import comb

import numpy as np

V = os.path.dirname(os.path.abspath(__file__))
ARM, SEEDS = "deploylong7mr17w", range(11, 21)
CONDS = ["base", "v06", "v08", "v12", "v14", "fric025", "fric015", "fric100", "mass120", "mass135", "up4", "down4", "side4", "push"]
EXTRA = ["up2", "down2", "side2"]  # added after a one-walk look at 4 deg; not in the registered family, reported as read
import sys
if len(sys.argv) > 1 and sys.argv[1] == "gen2":  # (GEN2, 27 Nov evening): its own family of 6 conditions x 3 costs
    CONDS, EXTRA = ["base", "rough5", "rough10", "elliptic", "soft", "stiff", "euler"], []
NAMES = ["flight", "slip", "shake"]


def sign_p(k, n):
    """One-sided exact sign test: P(X >= k), X ~ Bin(n, 1/2)."""
    return sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n


rows, tests = {}, []
for c in CONDS + EXTRA:
    d = [json.load(open(f"{V}/general/{ARM}_s{s}_{c}.json")) for s in SEEDS if os.path.exists(f"{V}/general/{ARM}_s{s}_{c}.json")]
    up1 = np.mean([x["results"]["u1"]["upright"] for x in d]); up0 = np.mean([x["results"]["u0"]["upright"] for x in d])
    pairs = [(x["results"]["u1"]["cost"], x["results"]["u0"]["cost"]) for x in d if x["results"]["u1"]["cost"] and x["results"]["u0"]["cost"]]
    lower = [sum(b[j] < a[j] for a, b in pairs) for j in range(3)]
    change = [float(np.mean([(b[j] - a[j]) / a[j] for a, b in pairs if a[j] > 0])) for j in range(3)]
    sp1 = np.mean([x["results"]["u1"]["speed"] for x in d if x["results"]["u1"]["speed"]]); sp0 = np.mean([x["results"]["u0"]["speed"] for x in d if x["results"]["u0"]["speed"]])
    rows[c] = dict(seeds=len(d), n_pairs=len(pairs), upright_u1=up1, upright_u0=up0, lower=lower, mean_change=change, speed_u1=sp1, speed_u0=sp0,
                   p=[sign_p(k, len(pairs)) for k in lower])
    if c not in ["base"] + EXTRA:
        tests += [(rows[c]["p"][j], c, j) for j in range(3)]
# Holm over the tests of the changed conditions (39 for GEN, 18 for GEN2)
tests.sort(); m = len(tests); adj, run = {}, 0.0
for i, (p, c, j) in enumerate(tests):
    run = max(run, min(1.0, (m - i) * p)); adj[(c, j)] = run
print(f"{'condition':9s} {'seeds':>5s} {'upright u1/u0':>14s} {'speed u1 -> u0':>16s}   cost lower at u 0 on (seeds) and mean change, Holm p")
for c in CONDS + EXTRA:
    if not rows[c]['n_pairs']:
        print(f"{c:9s} no episode stayed up at both u"); continue
    r = rows[c]
    cells = []
    for j in range(3):
        ok = r["lower"][j] >= 9 and (c in ["base"] + EXTRA or adj[(c, j)] <= 0.05)
        cells.append(f"{NAMES[j]} {r['lower'][j]}/{r['n_pairs']} {100 * r['mean_change'][j]:+.0f}%" + ("" if c in ["base"] + EXTRA else f" p={adj[(c, j)]:.3f}") + (" OK" if ok else " --"))
        r.setdefault("steers", []).append(bool(ok))
    walk = r["upright_u1"] >= 0.9 and r["upright_u0"] >= 0.9
    r["walk_holds"] = bool(walk)
    print(f"{c:9s} {r['seeds']:5d} {100 * r['upright_u1']:6.0f}%/{100 * r['upright_u0']:3.0f}% {r['speed_u1']:7.3f} -> {r['speed_u0']:.3f}   " + "; ".join(cells) + ("" if walk else "   (walk does NOT hold)"))
json.dump(dict(rows=rows, holm={f"{c}:{NAMES[j]}": v for (c, j), v in adj.items()}), open(f"{V}/general/summary{'_gen2' if len(sys.argv) > 1 and sys.argv[1] == 'gen2' else ''}.json", "w"), indent=1)
