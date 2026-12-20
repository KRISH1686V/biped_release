"""(DIAG-GAP, registered 28 Nov 2026) Does the foot gap narrow while the budget gate is closed? gait_limits.py's line and walks (robot-like line,
aligned meshes, 9900-9909, 20 s, 0.1 m/s, steps after the first second); per control step the foot gap (env.stance_width_now), whether any budget is
overdrawn and the soft gate factor exp(-sum(excess / capacity)), as budget_env computes them. Reports, per u: share of steps overdrawn overall and among
steps with gap < 85 mm and < 80 mm, mean factor, and the gap's p1 / median with the gate open and closed.
Usage: gap_gate_diag.py ARM:SEED ... -> printed, and gapdiag/<arm>_s<seed>.json. Simulator only, CPU only."""
import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
V = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V)
import straight_check as sc  # noqa: E402  (sets the aligned meshes)
rs = sc.rs
STEPS = 1000


def walk(policy, arm, seed, s, u):
    env = rs.make_env(arm, seed, STEPS)
    o, _ = env.reset(seed=s, options={"desired_goal": np.array([rs.CMD, 0, 0, u, u, u], np.float32)})
    env._bias = {"joint_pos": np.zeros(env.num_joints, np.float32), "gyro": np.zeros(3, np.float32), "gravity": rs.G_BIAS.copy()}
    gap, over, fac = [], [], []
    for k in range(STEPS):
        o, _, term, trunc, info = env.step(np.asarray(policy(o), np.float32))
        if k >= 50:
            gap.append(env.stance_width_now() * 1000)
            over.append(bool(info["budget_overdrawn"]))
            fac.append(float(np.exp(-(np.maximum(0.0, env._deficit - env._capacity) / env._capacity).sum())))
        if term or trunc:
            break
    env.close()
    return np.array(gap), np.array(over), np.array(fac)


out = {}
for spec in sys.argv[1:]:
    arm, seed = spec.split(":"); seed = int(seed)
    policy, _ = rs.load_policy(f"{rs.R}/checkpoints/fast_{rs.run_name(arm)}_20261102_seed{seed}/seed_{seed}/sb3_her_final.pt")
    res = {}
    for u in (1.0, 0.0):
        W = [walk(policy, arm, seed, s, u) for s in sc.WALKS]
        g = np.concatenate([w[0] for w in W]); o = np.concatenate([w[1] for w in W]); f = np.concatenate([w[2] for w in W])
        r = dict(steps=int(len(g)), over_all=float(o.mean()), over_lt85=float(o[g < 85].mean()) if (g < 85).any() else None,
                 over_lt80=float(o[g < 80].mean()) if (g < 80).any() else None, n_lt85=int((g < 85).sum()), n_lt80=int((g < 80).sum()),
                 factor_mean=float(f.mean()), gap_p1_open=float(np.percentile(g[~o], 1)) if (~o).any() else None,
                 gap_p1_closed=float(np.percentile(g[o], 1)) if o.any() else None,
                 gap_med_open=float(np.median(g[~o])) if (~o).any() else None, gap_med_closed=float(np.median(g[o])) if o.any() else None)
        res[f"u{u:g}"] = r
        print(arm, seed, f"u {u:g}", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    out[spec] = res
    os.makedirs(f"{V}/gapdiag", exist_ok=True)
    json.dump(res, open(f"{V}/gapdiag/{arm}_s{seed}.json", "w"), indent=1)
