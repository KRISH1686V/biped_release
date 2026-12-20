"""STEER (29 Nov 2026, WORKING_RULES): can a budget policy be steered by moving its heading target, with no retraining? The policy holds its start heading
through the heading input; on the robot the runner computes that input, so it can subtract a slowly moving target. Walk: STRAIGHT_S straight, then the
target ramps at RATE rad/s for RAMP_S, then holds for HOLD_S. Input = clip(scale * (heading change + offset - target)), heading change from the true body
orientation (as the robot's IMU orientation), as knob_straight_eval mode "true". Robot-like line (or strict), knob u fixed, 0.1 m/s, CPU only.
Usage: heading_steer_eval.py ARM SEED RATE OFFSET_DEG [U] [LINE] [SEED0]  ->  steer/<arm>_s<seed>_<rate>_<offset>_u<u>_<line>_<seed0>.json"""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
V = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, V)
import heading_integral_eval as hi  # noqa: E402

rs, sc = hi.rs, hi.sc
S = 50
STRAIGHT_S, RAMP_S, HOLD_S = 10.0, 15.0, 10.0


def walk(policy, arm, seed, s, rate, offset, u, line):
    n0, n1 = int(STRAIGHT_S * S), int((STRAIGHT_S + RAMP_S) * S)
    steps = int((STRAIGHT_S + RAMP_S + HOLD_S) * S)
    env = hi.make_line(arm, seed, steps, line)
    o, _ = env.reset(seed=s, options={"desired_goal": np.array([rs.CMD, 0, 0, u, u, u], np.float32)})
    env._bias = {"joint_pos": np.zeros(env.num_joints, np.float32), "gyro": np.zeros(3, np.float32), "gravity": rs.G_BIAS.copy()}
    idx = -(len(env.cost_names) + 1)
    y0 = np.radians(sc.yaw(env.data.qpos[3:7])); prev = y0; unwrapped = 0.0; p0 = env.data.qpos[:2].copy()
    c, s_ = np.cos(y0), np.sin(y0)
    target = 0.0

    def fix(o):
        o["observation"][idx] = float(np.clip(env.heading_scale * (unwrapped + np.radians(offset) - target), -env.heading_clip, env.heading_clip))
        return o
    o = fix(o)
    P, Y, TG, GAP, TILT, fell = [], [], [], [], [], None
    for k in range(steps):
        if n0 <= k < n1:
            target += rate / S
        o, _, term, trunc, _ = env.step(np.asarray(policy(o), np.float32))
        y = np.radians(sc.yaw(env.data.qpos[3:7])); unwrapped += float(np.angle(np.exp(1j * (y - prev)))); prev = y
        o = fix(o)
        d = env.data.qpos[:2] - p0
        P.append((c * d[0] + s_ * d[1], -s_ * d[0] + c * d[1])); Y.append(unwrapped); TG.append(target)
        if k >= S:
            GAP.append(env.stance_width_now() * 1000)
            TILT.append(float(np.degrees(np.arccos(np.clip(env.data.xmat[env.torso_body_id][8], -1, 1)))))
        if term:
            fell = (k + 1) / S
            break
        if trunc:
            break
    env.close()
    Y, TG, P = np.array(Y), np.array(TG), np.array(P)
    out = dict(seed=s, fell_at_s=fell, gap=GAP, tilt=TILT, path=P[::25].round(3).tolist())
    if fell is None:
        a = n1 - int(10 * S)  # the ramp's last 10 s
        out.update(yaw_rate=float((Y[n1 - 1] - Y[a]) / ((n1 - 1 - a) / S)), err_end_deg=float(np.degrees(Y[-1] - TG[-1])),
                   heading_end_deg=float(np.degrees(Y[-1])), target_end_deg=float(np.degrees(TG[-1])),
                   speed=float(np.hypot(*(P[-1] - P[int(5 * S)])) / ((len(P) - 1 - int(5 * S)) / S)))
    return out


def main():
    arm, seed, rate, offset = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    u = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    line = sys.argv[6] if len(sys.argv) > 6 else "robot"
    s0 = int(sys.argv[7]) if len(sys.argv) > 7 else 9940
    policy, _ = rs.load_policy(f"{rs.R}/checkpoints/fast_{rs.run_name(arm)}_20261102_seed{seed}/seed_{seed}/sb3_her_final.pt")
    rows = [walk(policy, arm, seed, s, rate, offset, u, line) for s in range(s0, s0 + 10)]
    up = [r for r in rows if r["fell_at_s"] is None]
    summ = dict(upright=len(up), fell_at_s=[r["fell_at_s"] for r in rows if r["fell_at_s"] is not None])
    if up:
        gap = np.concatenate([r["gap"] for r in up]); tilt = np.concatenate([r["tilt"] for r in up])
        rates = [r["yaw_rate"] for r in up]
        summ.update(rate_cmd=rate, yaw_rate_median=float(np.median(rates)), ratio_median=float(np.median(rates) / rate) if rate else None,
                    ratio_min=float(np.min(np.array(rates) / rate)) if rate else None,
                    err_end_median_deg=float(np.median([r["err_end_deg"] for r in up])), err_end_abs_max_deg=float(np.max([abs(r["err_end_deg"]) for r in up])),
                    target_end_deg=float(up[0]["target_end_deg"]), speed_median=float(np.median([r["speed"] for r in up])),
                    gap_p1=float(np.percentile(gap, 1)), gap_p99=float(np.percentile(gap, 99)), tilt_p99=float(np.percentile(tilt, 99)), tilt_max=float(tilt.max()))
    for r in rows:
        r.pop("gap"); r.pop("tilt")
    os.makedirs(f"{V}/steer", exist_ok=True)
    tag = f"{arm}_s{seed}_{rate:g}_{offset:g}_u{u:g}_{line}_{s0}"
    json.dump(dict(arm=arm, seed=seed, rate=rate, offset_deg=offset, u=u, line=line, seed0=s0, summary=summ, walks=rows), open(f"{V}/steer/{tag}.json", "w"), indent=1)
    print(tag, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summ.items()}), flush=True)


if __name__ == "__main__":
    main()
