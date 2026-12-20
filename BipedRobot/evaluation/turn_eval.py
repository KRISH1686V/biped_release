"""(F17) Turning, by the rule of 17 Nov 20:52: on the robot-like line of 13 Nov (robotline_switch.py), r18bT keeps at least 9/10 walks up at yaw
commands 0 and +-0.2 rad/s; its mean yaw rate (steps 100-500) is within 0.05 rad/s of the command; and at command 0 its heading drift over
10 s is no worse than r18b's on the same seed. u 0.5, forward 0.1 m/s, test seeds 9800-9809. Usage: turn_eval.py OUT_JSON. Written 21 Nov 2026."""
import json
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robotline_switch as rs  # noqa: E402

U = [0.5, 0.5, 0.5]
ARM = sys.argv[2] if len(sys.argv) > 2 else "r18bT"  # 21 Nov: r18bT2 by the same rule


def yaw_of(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def walk(env, policy, s, yaw_cmd, steps=500):
    o, _ = env.reset(seed=s, options={"desired_goal": np.array([rs.CMD, 0.0, yaw_cmd, *U], np.float32)})
    env._bias = {"joint_pos": np.zeros(env.num_joints, np.float32), "gyro": np.zeros(3, np.float32), "gravity": rs.G_BIAS.copy()}
    Y, X = [], []
    for k in range(steps):
        o, _, term, trunc, _ = env.step(np.asarray(policy(o), np.float32))
        Y.append(yaw_of(env.data.qpos[3:7])); X.append(env.data.qpos[:2].copy())
        if term: return dict(fell=True)
        if trunc: break
    Y = np.unwrap(np.array(Y)); X = np.array(X)
    return dict(fell=False, rate=float((Y[499] - Y[100]) / (399 * 0.02)), drift=float(abs(Y[499] - Y[0])), speed=float(np.linalg.norm(X[499] - X[100]) / (399 * 0.02)))


def run(arm, seed, cmds):
    policy, _ = rs.load_policy(f"{rs.R}/checkpoints/fast_{rs.run_name(arm)}_20261102_seed{seed}/seed_{seed}/sb3_her_final.pt")
    env = rs.make_env(arm, seed, 500); res = {}
    for c in cmds:
        ws = [walk(env, policy, s, c) for s in range(rs.SEED0, rs.SEED0 + rs.WALKS)]; ok = [w for w in ws if not w["fell"]]
        res[f"{c:+.1f}"] = dict(up=len(ok), rate=float(np.mean([w["rate"] for w in ok])) if ok else None, drift=float(np.mean([w["drift"] for w in ok])) if ok else None,
                                speed=float(np.mean([w["speed"] for w in ok])) if ok else None)
    env.close(); return res


out = {}
for s in (11, 12, 13):
    t = run(ARM, s, (0.0, 0.2, -0.2)); b = run("r18b", s, (0.0,))
    up_ok = all(t[k]["up"] >= 9 for k in t)
    rate_ok = all(t[k]["rate"] is not None and abs(t[k]["rate"] - float(k)) <= 0.05 for k in t)
    drift_ok = t["+0.0"]["drift"] is not None and b["+0.0"]["drift"] is not None and t["+0.0"]["drift"] <= b["+0.0"]["drift"]
    out[s] = dict(turning=t, r18bT=t, r18b=b, up_ok=up_ok, rate_ok=rate_ok, drift_ok=drift_ok, passes=bool(up_ok and rate_ok and drift_ok))
    print(s, json.dumps(out[s]), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("passing seeds:", sum(v["passes"] for v in out.values()), "of 3")
