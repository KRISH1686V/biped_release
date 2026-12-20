"""Heading check (registered 23 Nov 2026, WORKING_RULES ROUND 21): does a policy walk straight? Robot-like line of 13 Nov (robotline_switch.py:
fitted servo, 20 ms delay, 0.5 deg deadband, duty 0.65, gravity-sensor offset 6 deg forward and 5 deg right) on the owner's aligned robot_v2 meshes,
0.1 m/s straight ahead, no turn command. 10 walks of 20 s (walk seeds 9800-9809) at each of u 1, 0.5, 0, plus 10 walks with the dial switched 1 -> 0
at 10 s. Per walk: heading change at 10 s and 20 s (deg, left positive), sideways offset and forward distance at 20 s (m), upright, and, for the switch,
commanded and measured joint shake (5-25 Hz) before and after. Simulator only, CPU only.
Usage: heading_eval.py ARM SEED [CHECKPOINT_FILE]   (ARM as in robotline_switch.py: r18b, r18bH, or a full run name). Writes heading/<arm>_s<seed>.json."""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np

V = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V)
import robotline_switch as rs  # noqa: E402

XML = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "envs/assets/robotV2/robot_v2_train.xml")
_cfg = rs.cfg_of


def cfg_of(arm, seed):
    c = _cfg(arm, seed)
    for d in (c, c.get("validity", {})):
        for k in ("xml_path", "require_xml"):
            if k in d:
                d[k] = XML
    return c


rs.cfg_of = cfg_of
STEPS, KS, WALKS = 1000, 500, range(9800, 9810)


def yaw(q):
    w, x, y, z = q
    return np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def walk(policy, arm, seed, s, u0, u1=None):
    env = rs.make_env(arm, seed, STEPS)
    assert env.xml_path == XML, env.xml_path
    o, _ = env.reset(seed=s, options={"desired_goal": np.array([rs.CMD, 0, 0, *u0], np.float32)})
    env._bias = {"joint_pos": np.zeros(env.num_joints, np.float32), "gyro": np.zeros(3, np.float32), "gravity": rs.G_BIAS.copy()}
    P, Y, Q, T, fell = [], [], [], [], False
    for k in range(STEPS):
        if u1 is not None and k == KS:
            env.set_budget(np.asarray(u1, np.float32))
            o["desired_goal"] = np.concatenate((o["desired_goal"][:3], np.asarray(u1, np.float32))).astype(np.float32)
        o, _, term, trunc, _ = env.step(np.asarray(policy(o), np.float32))
        P.append(env.data.qpos[:2].copy()); Y.append(yaw(env.data.qpos[3:7]))
        Q.append(env.data.qpos[env.joint_qpos_adrs].copy()); T.append(env.data.ctrl[env.actuator_ids].copy())
        if term:
            fell = True; break
        if trunc:
            break
    env.close()
    P = np.array(P) - P[0]; Y = np.degrees(np.unwrap(np.radians(Y))); Y = Y - Y[0]
    heading0 = np.radians(yaw(np.array([1.0, 0, 0, 0])))  # start heading is +x in the world for every reset
    side = float(-np.sin(heading0) * P[-1, 0] + np.cos(heading0) * P[-1, 1])
    out = dict(seed=s, up=not fell, steps=len(Y), heading_10s=float(Y[min(499, len(Y) - 1)]), heading_20s=float(Y[-1]),
               forward_20s=float(P[-1, 0]), side_20s=side)
    if u1 is not None and len(Q) == STEPS:
        Qd, Td = np.array(Q), np.array(T)
        sh = lambda A, a, b: float(np.degrees(rs.band(A[a:b])).mean())
        out.update(cmd_shake=[sh(Td, 100, 500), sh(Td, 600, 1000)], joint_shake=[sh(Qd, 100, 500), sh(Qd, 600, 1000)])
    return out


def main():
    arm, seed = sys.argv[1], int(sys.argv[2])
    ck = sys.argv[3] if len(sys.argv) > 3 else "sb3_her_final.pt"  # an earlier checkpoint gives a preview only, never the registered result
    tag = "" if ck == "sb3_her_final.pt" else "_" + ck.replace("sb3_her_model_", "").replace("_steps.pt", "")
    policy, steps_trained = rs.load_policy(f"{rs.R}/checkpoints/fast_{rs.run_name(arm)}_20261102_seed{seed}/seed_{seed}/{ck}")
    res = {"arm": arm, "seed": seed, "steps_trained": steps_trained, "line": "robot-like 13 Nov, aligned meshes", "settings": {}}
    for name, u0, u1 in (("u1", [1.0] * 3, None), ("u0.5", [0.5] * 3, None), ("u0", [0.0] * 3, None), ("switch_1_to_0", [1.0] * 3, [0.0] * 3)):
        rows = [walk(policy, arm, seed, s, u0, u1) for s in WALKS]
        up = [r for r in rows if r["up"]]
        h20 = np.abs([r["heading_20s"] for r in up]) if up else np.array([np.nan])
        res["settings"][name] = dict(walks=rows, upright=len(up) / len(rows), median_abs_heading_20s=float(np.median(h20)),
                                     max_abs_heading_20s=float(np.max(h20)), mean_forward_20s=float(np.mean([r["forward_20s"] for r in up])) if up else None)
        print(name, f"up {len(up)}/{len(rows)}, |heading| at 20 s median {np.median(h20):.1f} max {np.max(h20):.1f} deg", flush=True)
    os.makedirs(f"{V}/heading", exist_ok=True)
    json.dump(res, open(f"{V}/heading/{arm}_s{seed}{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
