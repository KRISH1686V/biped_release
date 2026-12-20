"""(LONG) 60-s walks by the rule of 21 Nov (WORKING_RULES): upright share; speed and normalized cost per 10-s block; exact 2-s window satisfaction
over steps 100-3000; r17wLV against c17epLV (10-s and 60-s allowance); r17w and c17ep (levels hidden) for reference. Descriptive at 3 seeds. 21 Nov 2026."""
import glob, json
import numpy as np
import primary_analysis as pa
key = lambda u: ",".join(f"{u:g}" for _ in range(3))
ARMS = [("r17wLV (window, levels seen)", "deploylong7mr17wLV", ""), ("c17epLV, 10-s allowance", "deploylong7mc17epLV", "_a500"), ("c17epLV, 60-s allowance", "deploylong7mc17epLV", "_a3000"),
        ("r17w (window, levels hidden)", "deploylong7mr17w", ""), ("c17ep, 10-s allowance (hidden)", "deploylong7mc17ep", "_a500")]
out = ["## (LONG) 60-s walks (3000 steps, 30 walks per seed, seeds 11-13)", "", "| arm | u | upright | speed per 10-s block | norm. cost per block (mean of c/r(u)) | block 6 vs 1: speed, cost | exact 2-s window sat. |", "|---|---|---|---|---|---|---|"]
res = {}
for nm, a, tag in ARMS:
    for u in (0.5, 0.0):
        R = []
        for s in (11, 12, 13):
            f = f"compare_long60/{a}_s{s}{tag}.json"
            d = json.load(open(f)); x = pa.res(d, [u] * 3); R.append(x)
        up = np.mean([x["up"] for x in R]); bs = np.mean([x["block_speed"] for x in R if x.get("block_speed")], axis=0)
        bc = np.mean([np.mean(np.array(x["block_cost"]) / pa.r(u)[None, :], axis=1) for x in R if x.get("block_cost")], axis=0)
        sat = 100 * np.mean([x["exact"][key(u)]["window_ok"] for x in R])
        res[(nm, u)] = (up, bs, bc, sat)
        out.append(f"| {nm} | {u:g} | {100*up:.0f}% | {' '.join(f'{v:.3f}' for v in bs)} | {' '.join(f'{v:.2f}' for v in bc)} | {100*(bs[-1]/bs[0]-1):+.0f}%, {100*(bc[-1]/bc[0]-1):+.0f}% | {sat:.0f}% |")
open("results_long60_2026-11-21.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
