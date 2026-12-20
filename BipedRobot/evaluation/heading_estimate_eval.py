"""Which heading should the policy read? (26 Nov 2026.) Training feeds clip(scale x h) with h the sensed body-z yaw rate summed over time. While the torso rocks
and tilts, that sum drifts away from the true direction (r18bGcaps s11, u 0.5: input steady near -3 deg while the true direction goes to -27 deg in 60 s), so the
policy holds the wrong thing. Here the same policy reads, instead, MODE:
  sum   the training input (baseline);
  true  the true direction change (an ideal fused IMU orientation, as the robot's IMU quaternion gives);
  tilt  the sensed yaw rate projected on the sensed vertical, w . (-g/|g|), summed: what the runner can compute from gyro and gravity alone.
OFFSET_DEG is added to the input (the policy holds its input a few degrees off zero). Line as straight_check.py (robot-like servo, aligned meshes, sensor
offset), 0.1 m/s, no turn command. Usage: heading_estimate_eval.py ARM SEED MODE SEED0 [SECONDS] [LINE] [OFFSET_DEG]
-> hest/<arm>_s<seed>_<mode>_<seed0>_<line>_off<OFFSET>.json. CPU only, one thread."""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import torch

torch.set_num_threads(1)
V = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V)
import heading_integral_eval as hi  # noqa: E402  (lines: robot, harsh, worst)
rs, sc = hi.rs, hi.sc


def walk(policy, arm, seed, s, u, mode, steps, line, offset):
    env = hi.make_line(arm, seed, steps, line)
    o, _ = env.reset(seed=s, options={"desired_goal": np.array([rs.CMD, 0, 0, u, u, u], np.float32)})
    env._bias = {"joint_pos": np.zeros(env.num_joints, np.float32), "gyro": np.zeros(3, np.float32), "gravity": rs.G_BIAS.copy()}
    n, idx = env.num_joints, -(len(env.cost_names) + 1)
    fs = 42 * (env.history - 1)  # newest frame in the stacked history
    y0 = np.radians(sc.yaw(env.data.qpos[3:7])); est = 0.0; prev_y = y0; unwrapped = 0.0

    def fix(o):
        if mode != "sum":
            o["observation"][idx] = float(np.clip(env.heading_scale * (est + np.radians(offset)), -env.heading_clip, env.heading_clip))
        elif offset:
            o["observation"][idx] = float(np.clip(o["observation"][idx] + env.heading_scale * np.radians(offset), -env.heading_clip, env.heading_clip))
        return o
    o = fix(o)
    P, Y, T, fell = [], [], [], None
    for k in range(steps):
        o, _, term, trunc, _ = env.step(np.asarray(policy(o), np.float32))
        y = np.radians(sc.yaw(env.data.qpos[3:7])); unwrapped += float(np.angle(np.exp(1j * (y - prev_y)))); prev_y = y
        if mode == "true":
            est = unwrapped
        elif mode == "tilt":
            ob = o["observation"]
            w = ob[fs + 2 * n:fs + 2 * n + 3] / env.obs_scale["base_ang_vel"]
            g = ob[fs + 2 * n + 3:fs + 2 * n + 6] / env.obs_scale["proj_gravity"]
            est += float(np.dot(w, -g / max(np.linalg.norm(g), 1e-6))) * env.dt
        o = fix(o)
        P.append(env.data.qpos[:2].copy()); Y.append(np.degrees(unwrapped)); T.append(env.data.ctrl[env.actuator_ids].copy())
        if term:
            fell = (k + 1) * 0.02; break
        if trunc:
            break
    env.close()
    P = np.array(P) - P[0]; Y = np.array(Y); T = np.array(T)
    sh = [float(rs.band(T[a:a + 100]).mean() * 180 / np.pi) for a in range(100, len(T) - 99, 100)]
    at = lambda arr, t: float(arr[min(int(t / 0.02) - 1, len(arr) - 1)])
    return dict(seed=s, fell_at_s=fell, heading_20s=at(Y, 20), heading_40s=at(Y, 40), heading_end=float(Y[-1]), side_end=float(P[-1, 1]),
                forward_end=float(P[-1, 0]), cmd_shake=float(np.mean(sh)) if sh else None, path=P[::25].round(3).tolist())


def main():
    arm, seed, mode, s0 = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    seconds = float(sys.argv[5]) if len(sys.argv) > 5 else 60.0
    line = sys.argv[6] if len(sys.argv) > 6 else "robot"
    offset = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
    steps = int(seconds / 0.02)
    policy, _ = rs.load_policy(f"{rs.R}/checkpoints/fast_{rs.run_name(arm)}_20261102_seed{seed}/seed_{seed}/sb3_her_final.pt")
    res = dict(arm=arm, seed=seed, mode=mode, seed0=s0, seconds=seconds, line=line, offset_deg=offset, settings={})
    for u in (1.0, 0.5, 0.0):
        rows = [walk(policy, arm, seed, s, u, mode, steps, line, offset) for s in range(s0, s0 + 10)]
        up = [r for r in rows if r["fell_at_s"] is None]
        med = lambda key: float(np.median(np.abs([r[key] for r in up]))) if up else None
        st = dict(walks=rows, upright=len(up), median_abs_heading_end=med("heading_end"),
                  max_abs_heading_end=float(np.max(np.abs([r["heading_end"] for r in up]))) if up else None,
                  median_heading_end_signed=float(np.median([r["heading_end"] for r in up])) if up else None,
                  median_abs_side_end=med("side_end"), mean_forward_end=float(np.mean([r["forward_end"] for r in up])) if up else None,
                  mean_cmd_shake=float(np.mean([r["cmd_shake"] for r in up if r["cmd_shake"] is not None])) if up else None)
        res["settings"][f"u{u:g}"] = st
        f = lambda x, d=1: "-" if x is None else f"{x:.{d}f}"
        print(f"{arm} s{seed} {mode} off {offset:g} {line} u {u:g}: up {len(up)}/10; direction change at {seconds:.0f} s median |.| {f(st['median_abs_heading_end'])} "
              f"(signed {f(st['median_heading_end_signed'])}), max {f(st['max_abs_heading_end'])} deg; |sideways| median {f(st['median_abs_side_end'], 2)} m; "
              f"forward {f(st['mean_forward_end'], 2)} m; cmd shake {f(st['mean_cmd_shake'], 3)} deg", flush=True)
    os.makedirs(f"{V}/hest", exist_ok=True)
    json.dump(res, open(f"{V}/hest/{arm}_s{seed}_{mode}_{s0}_{line}_off{offset:g}.json", "w"))


if __name__ == "__main__":
    main()
