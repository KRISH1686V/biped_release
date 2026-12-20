"""(OFF, registered 30 Nov 2026 in WORKING_RULES) The hardware question in the simulator: joint shake of walker_main against the budgets-off
baseline at matched speed, on the robot-like line as the robot runs it (runner's start ramp, heading input from the true body orientation plus
the policy's offset, as start_ramp_eval.py). Per walk: measured and commanded joint shake, 5-25 Hz rms of the measured joint angles and of the
joint targets, mean over hip pitch and knee of both legs (joints 1, 3, 7, 9, training order), with robot_dial_analysis.band_rms; window 7-12 s
(the robot protocol's window) and, as a second reading, 3-20 s; speed = forward distance / walk time. 20-s walks on seeds 9850-9859. CPU only.
Usage:
  robot_compare_eval.py walk ARM SEED U CMD OFFSET [LINE]   -> rcomp/<arm>_s<seed>_u<U>_v<CMD>_<line>.json, one line printed
  robot_compare_eval.py test MAIN.json OFF1.json [OFF2.json ...]
      the registered test: MAIN (walker_main at u 0) against the OFF file whose median speed is nearest, and against the first OFF file
      (command 0.1): measured shake lower, one-sided Welch over the upright walks; commanded shake reported the same way."""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np  # noqa: E402

V = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, V)
S = 50
JOINTS = (1, 3, 7, 9)
SEEDS = range(9850, 9860)
SECONDS = 20.0
RAMP_S = 2.0


def walk(policy, arm, seed, s, line, u, cmd, offset_fn):
    import heading_integral_eval as hi
    from robot_dial_analysis import band_rms
    rs, sc = hi.rs, hi.sc
    steps = int(SECONDS * S)
    env = hi.make_line(arm, seed, steps, line)
    o, _ = env.reset(seed=s, options={"desired_goal": np.array([cmd, 0, 0, u, u, u], np.float32)})
    env._bias = {"joint_pos": np.zeros(env.num_joints, np.float32), "gyro": np.zeros(3, np.float32), "gravity": rs.G_BIAS.copy()}
    ramp = lambda t: min(1.0, max(t, 0.0) / RAMP_S)  # noqa: E731  the runner's start ramp (--ramp-s 2), as start_ramp_eval.py
    orig = env.gait_ref_pose
    base = env.default_qpos.astype(np.float64)
    env.gait_ref_pose = lambda t: base + ramp(t) * (orig(t) - base)
    idx = -(len(env.cost_names) + 1)
    y0 = np.radians(sc.yaw(env.data.qpos[3:7])); prev = y0; unwrapped = 0.0; p0 = env.data.qpos[:2].copy()
    c, s_ = np.cos(y0), np.sin(y0)

    def fix(o):
        o["observation"][idx] = float(np.clip(env.heading_scale * (unwrapped + np.radians(offset_fn([u] * 3))), -env.heading_clip, env.heading_clip))
        return o
    o = fix(o)
    T, Q, P, TILT, GAP, fell = [], [], [], [], [], None
    for k in range(steps):
        a = np.asarray(policy(o), np.float32) * np.float32(ramp(k / S))
        o, _, term, trunc, _ = env.step(a)
        y = np.radians(sc.yaw(env.data.qpos[3:7])); unwrapped += float(np.angle(np.exp(1j * (y - prev)))); prev = y
        o = fix(o)
        T.append(env.data.ctrl[env.actuator_ids].copy()); Q.append(np.array([env.data.qpos[a_] for a_ in env.joint_qpos_adrs]))
        d = env.data.qpos[:2] - p0
        P.append((c * d[0] + s_ * d[1], -s_ * d[0] + c * d[1]))
        TILT.append(float(np.degrees(np.arccos(np.clip(env.data.xmat[env.torso_body_id][8], -1, 1)))))
        if k >= S:
            GAP.append(env.stance_width_now() * 1000)
        if term:
            fell = (k + 1) / S
            break
        if trunc:
            break
    env.close()
    T, Q, P = np.degrees(np.array(T)), np.degrees(np.array(Q)), np.array(P)
    out = dict(seed=s, fell_at_s=fell, forward_m=float(P[-1, 0]), side_m=float(P[-1, 1]), speed=float(P[-1, 0]) / (len(P) / S),
               tilt_p99=float(np.percentile(TILT, 99)), gap_p1=float(np.percentile(GAP, 1)) if GAP else None,
               gap_p99=float(np.percentile(GAP, 99)) if GAP else None)
    for name, lo, hi_ in (("win", 7.0, 12.0), ("all", 3.0, SECONDS)):
        a_, b_ = int(lo * S), int(hi_ * S)
        if fell is None and len(T) >= b_:
            out[f"cmd_shake_{name}"] = float(band_rms(T[a_:b_, JOINTS], 5, 25).mean())
            out[f"meas_shake_{name}"] = float(band_rms(Q[a_:b_, JOINTS], 5, 25).mean())
    return out


def run_walks(arm, seed, u, cmd, off, line="robot"):
    import heading_integral_eval as hi
    from start_ramp_eval import offset_of
    policy, _ = hi.rs.load_policy(f"{hi.rs.R}/checkpoints/fast_{hi.rs.run_name(arm)}_20261102_seed{seed}/seed_{seed}/sb3_her_final.pt")
    rows = [walk(policy, arm, seed, s, line, u, cmd, offset_of(off)) for s in SEEDS]
    up = [r for r in rows if r["fell_at_s"] is None]
    med = lambda k: float(np.median([r[k] for r in up])) if up else None  # noqa: E731
    summ = dict(upright=len(up), speed=med("speed"), meas_shake_win=med("meas_shake_win"), cmd_shake_win=med("cmd_shake_win"),
                meas_shake_all=med("meas_shake_all"), cmd_shake_all=med("cmd_shake_all"),
                gap_p1_min=min((r["gap_p1"] for r in up if r["gap_p1"] is not None), default=None), tilt_p99_max=max((r["tilt_p99"] for r in up), default=None))
    os.makedirs(f"{V}/rcomp", exist_ok=True)
    tag = f"{arm}_s{seed}_u{u:g}_v{cmd:g}_{line}"
    json.dump(dict(arm=arm, seed=seed, u=u, cmd=cmd, offset=off, line=line, seeds=list(SEEDS), seconds=SECONDS, ramp_s=RAMP_S, summary=summ, walks=rows),
              open(f"{V}/rcomp/{tag}.json", "w"), indent=1)
    print(tag, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.items()}), flush=True)


def welch_one_sided(a, b):
    """H1: mean(a) < mean(b). Returns (difference a - b, t, df, p)."""
    from scipy import stats
    a, b = np.asarray(a, float), np.asarray(b, float)
    t, p2 = stats.ttest_ind(a, b, equal_var=False)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    p = p2 / 2 if t < 0 else 1 - p2 / 2
    return float(a.mean() - b.mean()), float(t), float(df), float(p)


def test(main_file, off_files):
    M = json.load(open(main_file))
    O = [json.load(open(f)) for f in off_files]
    ms = M["summary"]["speed"]
    nearest = min(O, key=lambda d: abs((d["summary"]["speed"] or 1e9) - ms))
    for label, d in (("nearest speed", nearest), ("command 0.1 (first file)", O[0])):
        print(f"walker_main u {M['u']:g} (speed {ms:.3f}) against OFF command {d['cmd']:g} (speed {d['summary']['speed']:.3f}), {label}:")
        for key in ("meas_shake_win", "cmd_shake_win", "meas_shake_all"):
            a = [w[key] for w in M["walks"] if key in w]; b = [w[key] for w in d["walks"] if key in w]
            if len(a) >= 2 and len(b) >= 2:
                diff, t, df, p = welch_one_sided(a, b)
                print(f"  {key}: {np.mean(a):.3f} vs {np.mean(b):.3f} deg (n {len(a)}, {len(b)}), difference {diff:+.3f} ({100 * diff / np.mean(b):+.0f}%),"
                      f" one-sided Welch t {t:.2f}, df {df:.1f}, p {p:.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "walk":
        run_walks(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6], sys.argv[7] if len(sys.argv) > 7 else "robot")
    elif sys.argv[1] == "test":
        test(sys.argv[2], sys.argv[3:])
