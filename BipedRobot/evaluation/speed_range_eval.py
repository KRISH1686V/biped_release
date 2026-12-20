"""SPEED (29 Nov 2026, WORKING_RULES): start_ramp_eval's robot start at a chosen forward command. Usage: speed_range_eval.py ARM SEED LINE U VX OFFSET [SEED0] [SECONDS]
-> speed/<arm>_s<seed>_<line>_u<U>_vx<VX>_<seed0>.json"""
import json, os, sys
import numpy as np
V = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V)
import start_ramp_eval as se  # noqa: E402

arm, seed, line, u, vx, off = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
s0 = int(sys.argv[7]) if len(sys.argv) > 7 else 9830
seconds = float(sys.argv[8]) if len(sys.argv) > 8 else 20.0
se.rs.CMD = vx  # the goal start_ramp_eval.walk builds: [CMD, 0, 0, u, u, u]
policy, _ = se.rs.load_policy(f"{se.rs.R}/checkpoints/fast_{se.rs.run_name(arm)}_20261102_seed{seed}/seed_{seed}/sb3_her_final.pt")
rows = [se.walk(policy, arm, seed, s, line, u, u, 0.0, 2.0, se.offset_of(off), seconds, 1.0) for s in range(s0, s0 + 10)]
up = [r for r in rows if r["fell_at_s"] is None]
gap = np.concatenate([r["gap"] for r in rows])
summ = dict(cmd=vx, upright=len(up), speed_median=float(np.median([r["forward_m"] / seconds for r in up])) if up else None,
            side_abs_median=float(np.median([abs(r["side_m"]) for r in up])) if up else None,
            gap_p1=float(np.percentile(gap, 1)), gap_p99=float(np.percentile(gap, 99)), tilt_p99=float(np.median([r["tilt_p99"] for r in rows])))
os.makedirs(f"{V}/speed", exist_ok=True)
for r in rows:
    r.pop("gap")
json.dump(dict(arm=arm, seed=seed, line=line, u=u, vx=vx, offset=off, summary=summ, walks=rows), open(f"{V}/speed/{arm}_s{seed}_{line}_u{u:g}_vx{vx:g}_{s0}.json", "w"), indent=1)
print(f"u{u:g} vx {vx:.2f}: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summ.items()}), flush=True)
