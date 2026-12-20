"""Straight walking with an integral term on the heading input (26 Nov 2026, owner: "make sure it is walking straight without any change in direction").
The policy reads its heading change h (sensed yaw rate summed since the start) as clip(scale * h). It steers against h but tolerates a steady error, so
long walks drift (r18bGcaps s11: 8 / 23 / 14 deg at 60 s). Here the input becomes clip(scale * (h + KI * I)), I = integral of h over time, which
grows while an error persists and pushes the steady error to zero; the runner can do the same on the robot. Nothing in the policy changes.
Line as straight_check.py: robot-like servo on the owner's aligned meshes, measured sensor offset, 0.1 m/s, no turn command.
Per walk: heading at 20 / 60 s, sideways at 60 s, fall time, commanded joint shake 5-25 Hz (mean over 2-s windows after the first 2 s).
Usage: heading_integral_eval.py ARM SEED KI SEED0 [SECONDS] [LINE]   (10 walks from SEED0; LINE robot (default), harsh (+40 ms, 1.75 deg play),
worst (60 ms, 3 deg play, servo duty 0.55))  ->  hint/<arm>_s<seed>_ki<KI>_<SEED0>_<LINE>.json. CPU only, one thread."""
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
import straight_check as sc  # noqa: E402  (aligned meshes)
rs = sc.rs


_line_cfg = rs.line_cfg
PLAY = {}


def line_cfg(arm, seed, steps):
    """The robot-like line's config, plus in-loop gear play when a harsh or worst line asks for it (set before the env is built, as compare_eval.py)."""
    c = _line_cfg(arm, seed, steps)
    if PLAY:
        c.setdefault("validity", {})["servo_play"] = dict(PLAY)
    return c


rs.line_cfg = line_cfg


def make_line(arm, seed, steps, line):
    PLAY.clear()
    if line in ("harsh", "worst"):
        play = 1.75 if line == "harsh" else 3.0
        PLAY.update(deg=[play, play], stiffness=80.0, damping=1.0, motor_inertia=0.0234, link_armature=0.005)
    env = rs.make_env(arm, seed, steps)
    if line in ("harsh", "worst"):
        delay = 0.04 if line == "harsh" else 0.06
        env._play_on = True; env.enable_backlash = False
        env.enable_delay, env.delay_range, env.nominal_delay = True, (delay, delay), delay
        if line == "worst":
            env.duty_range = (0.55, 0.55)
    return env


def walk(policy, arm, seed, s, u, ki, steps, line):
    env = make_line(arm, seed, steps, line)
    o, _ = env.reset(seed=s, options={"desired_goal": np.array([rs.CMD, 0, 0, u, u, u], np.float32)})
    env._bias = {"joint_pos": np.zeros(env.num_joints, np.float32), "gyro": np.zeros(3, np.float32), "gravity": rs.G_BIAS.copy()}
    n_cost = len(env.cost_names); idx = -(n_cost + 1)
    integral, P, Y, T, fell = 0.0, [], [], [], None

    def fix(o):
        o["observation"][idx] = float(np.clip(env.heading_scale * (env._heading + ki * integral), -env.heading_clip, env.heading_clip))
        return o
    o = fix(o)
    for k in range(steps):
        o, _, term, trunc, _ = env.step(np.asarray(policy(o), np.float32))
        integral += env._heading * env.dt
        o = fix(o)
        P.append(env.data.qpos[:2].copy()); Y.append(sc.yaw(env.data.qpos[3:7])); T.append(env.data.ctrl[env.actuator_ids].copy())
        if term:
            fell = (k + 1) * 0.02; break
        if trunc:
            break
    env.close()
    P = np.array(P) - P[0]; Y = np.degrees(np.unwrap(np.radians(Y))); Y = Y - Y[0]; T = np.array(T)
    sh = [float(rs.band(T[a:a + 100]).mean() * 180 / np.pi) for a in range(100, len(T) - 99, 100)]
    at = lambda arr, t: float(arr[min(int(t / 0.02) - 1, len(arr) - 1)])
    return dict(seed=s, fell_at_s=fell, heading_20s=at(Y, 20), heading_end=float(Y[-1]), max_abs_heading=float(np.abs(Y).max()),
                side_end=float(P[-1, 1]), forward_end=float(P[-1, 0]), cmd_shake=float(np.mean(sh)) if sh else None, path=P[::25].round(3).tolist())


def main():
    arm, seed, ki, s0 = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    seconds = float(sys.argv[5]) if len(sys.argv) > 5 else 60.0
    line = sys.argv[6] if len(sys.argv) > 6 else "robot"
    steps = int(seconds / 0.02)
    policy, _ = rs.load_policy(f"{rs.R}/checkpoints/fast_{rs.run_name(arm)}_20261102_seed{seed}/seed_{seed}/sb3_her_final.pt")
    res = dict(arm=arm, seed=seed, ki=ki, seed0=s0, seconds=seconds, line=line, settings={})
    for u in (1.0, 0.5, 0.0):
        rows = [walk(policy, arm, seed, s, u, ki, steps, line) for s in range(s0, s0 + 10)]
        up = [r for r in rows if r["fell_at_s"] is None]
        med = lambda key: float(np.median(np.abs([r[key] for r in up]))) if up else None
        st = dict(walks=rows, upright=len(up), median_abs_heading_end=med("heading_end"), max_abs_heading_end=float(np.max(np.abs([r["heading_end"] for r in up]))) if up else None,
                  median_abs_side_end=med("side_end"), mean_forward_end=float(np.mean([r["forward_end"] for r in up])) if up else None,
                  mean_cmd_shake=float(np.mean([r["cmd_shake"] for r in up if r["cmd_shake"] is not None])) if up else None)
        res["settings"][f"u{u:g}"] = st
        f = lambda x, n=1: "-" if x is None else f"{x:.{n}f}"
        print(f"{arm} s{seed} KI {ki:g} {line} u {u:g}: up {len(up)}/10; |heading| at {seconds:.0f} s median {f(st['median_abs_heading_end'])}, max {f(st['max_abs_heading_end'])} deg; "
              f"|sideways| median {f(st['median_abs_side_end'], 2)} m; forward {f(st['mean_forward_end'], 2)} m; cmd shake {f(st['mean_cmd_shake'], 3)} deg", flush=True)
    os.makedirs(f"{V}/hint", exist_ok=True)
    json.dump(res, open(f"{V}/hint/{arm}_s{seed}_ki{ki:g}_{s0}_{line}.json", "w"))


if __name__ == "__main__":
    main()
