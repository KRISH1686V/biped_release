"""START (29 Nov 2026, WORKING_RULES): the robot's start as run_policy.py makes it. The runner scales the policy's actions AND the gait pattern's
swing about the standing pose by s(t) = scale * min(1, t / ramp_s) (control_loop ramp, PolicyCore.ref_pose ref_scale), on top of the pattern's own
trained ramp-in; no simulator test before this one did. Walk: knob U0 from the start, switching to U1 at SWITCH_S (U1 = U0: no switch); heading input
from the true body orientation (as the robot's IMU orientation) plus the offset (one number, or a per-knob table u:deg,... as
--heading-offset-by-knob); 0.1 m/s; CPU only.
Usage: start_ramp_eval.py ARM SEED LINE U0 U1 SWITCH_S RAMP_S OFFSET [SEED0] [SECONDS] [SCALE]   (RAMP_S 0: no runner ramp, the usual simulator start)
-> start/<arm>_s<seed>_<line>_u<U0>-<U1>@<SWITCH_S>_ramp<RAMP_S>_<seed0>.json"""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
V = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, V)
import heading_integral_eval as hi  # noqa: E402

rs, sc = hi.rs, hi.sc
S = 50


def offset_of(spec):
    """'-4.7' -> constant; '1:-3.8,0.5:-2.4,0:1.1' -> np.interp on the mean u, as run_policy.knob_offset_deg."""
    if ":" not in spec:
        c = float(spec)
        return lambda u: c
    pts = sorted((float(a), float(b)) for a, b in (p.split(":") for p in spec.split(",")))
    us, ds = zip(*pts)
    return lambda u: float(np.interp(float(np.mean(u)), us, ds))


def walk(policy, arm, seed, s, line, u0, u1, switch_s, ramp_s, offset_fn, seconds, scale):
    steps = int(seconds * S)
    env = hi.make_line(arm, seed, steps, line)
    o, _ = env.reset(seed=s, options={"desired_goal": np.array([rs.CMD, 0, 0, u0, u0, u0], np.float32)})
    env._bias = {"joint_pos": np.zeros(env.num_joints, np.float32), "gyro": np.zeros(3, np.float32), "gravity": rs.G_BIAS.copy()}
    ramp = (lambda t: scale * min(1.0, max(t, 0.0) / ramp_s)) if ramp_s > 0 else (lambda t: scale)
    if ramp_s > 0 or scale != 1.0:
        orig = env.gait_ref_pose
        base = env.default_qpos.astype(np.float64)
        env.gait_ref_pose = lambda t: base + ramp(t) * (orig(t) - base)  # the runner shrinks the pattern's swing with its ramp (ref_scale)
    idx = -(len(env.cost_names) + 1)
    u = u0
    y0 = np.radians(sc.yaw(env.data.qpos[3:7])); prev = y0; unwrapped = 0.0; p0 = env.data.qpos[:2].copy()
    c, s_ = np.cos(y0), np.sin(y0)

    def fix(o):
        o["observation"][idx] = float(np.clip(env.heading_scale * (unwrapped + np.radians(offset_fn([u] * 3))), -env.heading_clip, env.heading_clip))
        return o
    o = fix(o)
    P, TILT, GAP, fell = [], [], [], None
    ksw = int(switch_s * S) if u1 != u0 else None
    for k in range(steps):
        if ksw is not None and k == ksw:
            u = u1
            env.set_budget(np.full(3, u1, np.float32))  # as render_demo.py / knob_straight_eval.py
            o["desired_goal"] = np.concatenate((o["desired_goal"][:3], np.full(3, u1, np.float32))).astype(np.float32)
            o = fix(o)
        a = np.asarray(policy(o), np.float32) * np.float32(ramp(k / S))
        o, _, term, trunc, _ = env.step(a)
        y = np.radians(sc.yaw(env.data.qpos[3:7])); unwrapped += float(np.angle(np.exp(1j * (y - prev)))); prev = y
        o = fix(o)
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
    P = np.array(P); TILT = np.array(TILT)
    return dict(seed=s, fell_at_s=fell, tilt_max_first5=float(TILT[:5 * S].max()), tilt_p99=float(np.percentile(TILT, 99)), gap=GAP,
                forward_m=float(P[-1, 0]), side_m=float(P[-1, 1]), path=P[::25].round(3).tolist())


def main():
    arm, seed, line = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    u0, u1, switch_s, ramp_s, off = float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7]), sys.argv[8]
    s0 = int(sys.argv[9]) if len(sys.argv) > 9 else 9850
    seconds = float(sys.argv[10]) if len(sys.argv) > 10 else 30.0
    scale = float(sys.argv[11]) if len(sys.argv) > 11 else 1.0
    policy, _ = rs.load_policy(f"{rs.R}/checkpoints/fast_{rs.run_name(arm)}_20261102_seed{seed}/seed_{seed}/sb3_her_final.pt")
    rows = [walk(policy, arm, seed, s, line, u0, u1, switch_s, ramp_s, offset_of(off), seconds, scale) for s in range(s0, s0 + 10)]
    up = [r for r in rows if r["fell_at_s"] is None]
    falls = [r["fell_at_s"] for r in rows if r["fell_at_s"] is not None]
    gap = np.concatenate([r["gap"] for r in rows if r["gap"]]) if rows else np.zeros(1)
    summ = dict(upright=len(up), fell_at_s=falls, falls_first5=int(sum(f <= 5.0 for f in falls)),
                tilt_max_first5_median=float(np.median([r["tilt_max_first5"] for r in rows])), tilt_p99_median=float(np.median([r["tilt_p99"] for r in rows])),
                gap_p1=float(np.percentile(gap, 1)), gap_p99=float(np.percentile(gap, 99)),
                forward_median_m=float(np.median([r["forward_m"] for r in up])) if up else None)
    for r in rows:
        r.pop("gap")
    os.makedirs(f"{V}/start", exist_ok=True)
    tag = f"{arm}_s{seed}_{line}_u{u0:g}-{u1:g}@{switch_s:g}_ramp{ramp_s:g}_x{scale:g}_{s0}"
    json.dump(dict(arm=arm, seed=seed, line=line, u0=u0, u1=u1, switch_s=switch_s, ramp_s=ramp_s, offset=off, scale=scale, seed0=s0, seconds=seconds,
                   summary=summ, walks=rows), open(f"{V}/start/{tag}.json", "w"), indent=1)
    print(tag, json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in summ.items()}), flush=True)


if __name__ == "__main__":
    main()
