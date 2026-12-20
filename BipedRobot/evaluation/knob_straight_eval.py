"""Does the robot walk straight through knob changes? (29 Nov 2026, owner: "it is not walking straight after a knob".) Measures the PATH, not only the
body's heading: per knob segment, the travel direction (displacement over the segment's last 6 s, relative to the start heading) and the body's heading
change; for the whole walk, the sideways offset from the start line. Policy as on the robot: heading input from the IMU orientation (heading_estimate_eval
mode "true") plus the policy's offset; or MODE sum for the training input (the demo video's). Knob sequence SEQ, e.g. "1,0.5,0,1" (10 s each) as the demo.
Line as heading_estimate_eval (robot = robot-like line, harsh = strict line), 0.1 m/s.
Usage: knob_straight_eval.py ARM SEED MODE OFFSET_DEG [SEQ] [LINE] [SEED0] [SEG_S]  ->  kstraight/<arm>_s<seed>_<mode>_<offset>_<seq>_<line>_<seed0>.json.
CPU only, one thread."""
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
import heading_integral_eval as hi  # noqa: E402
rs, sc = hi.rs, hi.sc


def walk(policy, arm, seed, s, seq, seg_steps, mode, offsets, line):
    steps = seg_steps * len(seq)
    env = hi.make_line(arm, seed, steps, line)
    u = seq[0]
    o, _ = env.reset(seed=s, options={"desired_goal": np.array([rs.CMD, 0, 0, u, u, u], np.float32)})
    gb = rs.G_BIAS.copy() * (0.0 if os.environ.get("GBIAS") == "0" else 1.0)  # GBIAS=0: no gravity-sensor offset (29 Nov test)
    env._bias = {"joint_pos": np.zeros(env.num_joints, np.float32), "gyro": np.zeros(3, np.float32), "gravity": gb}
    offset = offsets[0]
    idx = -(len(env.cost_names) + 1)
    y0 = np.radians(sc.yaw(env.data.qpos[3:7])); prev = y0; unwrapped = 0.0; p0 = env.data.qpos[:2].copy()

    def fix(o):
        if mode == "true":
            o["observation"][idx] = float(np.clip(env.heading_scale * (unwrapped + np.radians(offset)), -env.heading_clip, env.heading_clip))
        elif offset:
            o["observation"][idx] = float(np.clip(o["observation"][idx] + env.heading_scale * np.radians(offset), -env.heading_clip, env.heading_clip))
        return o
    o = fix(o)
    c, s_ = np.cos(y0), np.sin(y0)
    P, Y, fell = [], [], None
    for k in range(steps):
        seg = k // seg_steps
        if k and k % seg_steps == 0:
            env.set_budget(np.full(3, seq[seg], np.float32))  # as render_demo.py
            offset = offsets[seg]  # 29 Nov: one offset per knob segment (OFFSET given as a/b/c/d)
            o["desired_goal"] = np.concatenate((o["desired_goal"][:3], np.full(3, seq[seg], np.float32))).astype(np.float32)
        o, _, term, trunc, _ = env.step(np.asarray(policy(o), np.float32))
        y = np.radians(sc.yaw(env.data.qpos[3:7])); unwrapped += float(np.angle(np.exp(1j * (y - prev)))); prev = y
        o = fix(o)
        d = env.data.qpos[:2] - p0
        P.append((c * d[0] + s_ * d[1], -s_ * d[0] + c * d[1])); Y.append(np.degrees(unwrapped))
        if term:
            fell = (k + 1) * 0.02; break
        if trunc:
            break
    env.close()
    P, Y = np.array(P), np.array(Y)
    segs = []
    for i, uu in enumerate(seq):
        a, b = i * seg_steps + int(4.0 / 0.02), (i + 1) * seg_steps - 1  # last 6 s of a 10-s segment
        if fell is not None and b >= len(P):
            break
        dx, dy = P[b] - P[a]
        segs.append(dict(u=uu, travel_deg=float(np.degrees(np.arctan2(dy, dx))), heading_change_deg=float(Y[b] - Y[i * seg_steps]),
                         heading_end_deg=float(Y[b]), side_end_m=float(P[b, 1]), speed=float(np.hypot(dx, dy) / ((b - a) * 0.02))))
    return dict(seed=s, fell_at_s=fell, segments=segs, side_end_m=float(P[-1, 1]), forward_end_m=float(P[-1, 0]), heading_end_deg=float(Y[-1]),
                path=np.array(P)[::25].round(3).tolist())


def main():
    arm, seed, mode, off_s = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    seq_s = sys.argv[5] if len(sys.argv) > 5 else "1,0.5,0,1"
    line = sys.argv[6] if len(sys.argv) > 6 else "robot"
    s0 = int(sys.argv[7]) if len(sys.argv) > 7 else 9940
    seg_s = float(sys.argv[8]) if len(sys.argv) > 8 else 10.0
    seq = [float(x) for x in seq_s.split(",")]
    offs = [float(x) for x in off_s.split("/")]
    offs = offs * len(seq) if len(offs) == 1 else offs
    assert len(offs) == len(seq), (offs, seq)
    policy, _ = rs.load_policy(f"{rs.R}/checkpoints/fast_{rs.run_name(arm)}_20261102_seed{seed}/seed_{seed}/sb3_her_final.pt")
    rows = [walk(policy, arm, seed, s, seq, int(seg_s / 0.02), mode, offs, line) for s in range(s0, s0 + 10)]
    up = [r for r in rows if r["fell_at_s"] is None]
    summ = dict(upright=len(up))
    for i, uu in enumerate(seq):
        tr = [r["segments"][i]["travel_deg"] for r in up]
        summ[f"seg{i}_u{uu:g}"] = dict(travel_median=float(np.median(tr)) if tr else None, travel_abs_median=float(np.median(np.abs(tr))) if tr else None,
                                      travel_abs_max=float(np.max(np.abs(tr))) if tr else None)
    sides = [r["side_end_m"] for r in up]
    summ["side_end_abs_median_m"] = float(np.median(np.abs(sides))) if sides else None
    summ["side_end_abs_max_m"] = float(np.max(np.abs(sides))) if sides else None
    summ["side_end_median_m"] = float(np.median(sides)) if sides else None
    out = dict(arm=arm, seed=seed, mode=mode, offset_deg=offs, gbias=os.environ.get("GBIAS", "1"), seq=seq, line=line, seed0=s0, seg_s=seg_s, summary=summ, walks=rows)
    os.makedirs(f"{V}/kstraight", exist_ok=True)
    tag = f"{arm}_s{seed}_{mode}_{off_s.replace('/', '_')}_{seq_s.replace(',', '-')}_{line}_{s0}" + ("_gb0" if os.environ.get("GBIAS") == "0" else "")
    json.dump(out, open(f"{V}/kstraight/{tag}.json", "w"), indent=1)
    print(tag, json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
