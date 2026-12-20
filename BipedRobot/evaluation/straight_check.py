"""Independent straight-walking check (25 Nov 2026, owner: "how can I know if it's walking straight, please check it"). Stricter than heading_eval.py:
60-s walks (three times longer), new walk seeds 9900-9909 never used before, at u 1, 0.5 and 0, each with the measured gravity-sensor offset (6 deg
forward, 5 deg right) and without it; robot-like line of 13 Nov on the owner's aligned meshes, 0.1 m/s straight ahead, no turn command.
Per walk: heading change at 20 s and 60 s (deg, left positive), sideways offset and forward distance at 60 s (m), fall time; the torso path is saved
every 0.5 s for plotting. Simulator only, CPU only. Usage: straight_check.py ARM SEED  ->  straight/<arm>_s<seed>.json"""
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
STEPS, WALKS = 3000, range(9900, 9910)


def yaw(q):
    w, x, y, z = q
    return np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def walk(policy, arm, seed, s, u, offset):
    env = rs.make_env(arm, seed, STEPS)
    assert env.xml_path == XML
    o, _ = env.reset(seed=s, options={"desired_goal": np.array([rs.CMD, 0, 0, *u], np.float32)})
    env._bias = {"joint_pos": np.zeros(env.num_joints, np.float32), "gyro": np.zeros(3, np.float32),
                 "gravity": rs.G_BIAS.copy() if offset else np.zeros(3, np.float32)}
    P, Y, fell = [], [], None
    for k in range(STEPS):
        o, _, term, trunc, _ = env.step(np.asarray(policy(o), np.float32))
        P.append(env.data.qpos[:2].copy()); Y.append(yaw(env.data.qpos[3:7]))
        if term:
            fell = (k + 1) * 0.02; break
        if trunc:
            break
    env.close()
    P = np.array(P) - P[0]; Y = np.degrees(np.unwrap(np.radians(Y))); Y = Y - Y[0]
    at = lambda arr, t: float(arr[min(int(t / 0.02) - 1, len(arr) - 1)])
    return dict(seed=s, fell_at_s=fell, heading_20s=at(Y, 20), heading_60s=at(Y, 60), forward_60s=float(P[-1, 0]), side_60s=float(P[-1, 1]),
                path=P[::25].round(3).tolist())


def main():
    arm, seed = sys.argv[1], int(sys.argv[2])
    policy, _ = rs.load_policy(f"{rs.R}/checkpoints/fast_{rs.run_name(arm)}_20261102_seed{seed}/seed_{seed}/sb3_her_final.pt")
    res = {"arm": arm, "seed": seed, "settings": {}}
    for off in (True, False):
        for u in (1.0, 0.5, 0.0):
            rows = [walk(policy, arm, seed, s, [u] * 3, off) for s in WALKS]
            up = [r for r in rows if r["fell_at_s"] is None]
            h60 = np.abs([r["heading_60s"] for r in up]) if up else np.array([np.nan])
            name = f"u{u:g}_{'offset' if off else 'no_offset'}"
            res["settings"][name] = dict(walks=rows, upright=len(up), median_abs_heading_60s=float(np.median(h60)), max_abs_heading_60s=float(np.max(h60)),
                                         median_abs_side_60s=float(np.median(np.abs([r["side_60s"] for r in up]))) if up else None,
                                         mean_forward_60s=float(np.mean([r["forward_60s"] for r in up])) if up else None)
            st = res["settings"][name]
            print(f"{name}: up {len(up)}/10, |heading| at 60 s median {st['median_abs_heading_60s']:.1f} max {st['max_abs_heading_60s']:.1f} deg, "
                  f"|side| median {st['median_abs_side_60s'] if st['median_abs_side_60s'] is not None else float('nan'):.2f} m, forward {st['mean_forward_60s'] if st['mean_forward_60s'] is not None else float('nan'):.2f} m", flush=True)
    os.makedirs(f"{V}/straight", exist_ok=True)
    json.dump(res, open(f"{V}/straight/{arm}_s{seed}.json", "w"))


if __name__ == "__main__":
    main()
