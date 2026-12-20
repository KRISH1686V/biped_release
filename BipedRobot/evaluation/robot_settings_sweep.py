"""Robot settings sweep (27 Nov 2026, registered in WORKING_RULES). The robot pick r18bGcaps s11 with the IMU heading (offset -4.7 deg) on the realistic
harsh line (robot-like servo on the aligned meshes, sensor offset, 40 ms delay, in-loop gear play 1.75 deg), 20-s walks on new seeds 9970-9979, at one
runner setting: knob u (all three budgets), speed command, action scale (the runner's --action-scale multiplies the policy's action before its filter,
as here before env.step). Usage: robot_settings_sweep.py U SPEED SCALE  ->  sweep/u<U>_v<SPEED>_a<SCALE>.json. CPU only, one thread."""
import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import torch
torch.set_num_threads(1)
V = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V)
import heading_integral_eval as hi  # noqa: E402
rs, sc = hi.rs, hi.sc
ARM, SEED, OFFSET, STEPS = "r18bGcaps", 11, -4.7, 1000


def walk(policy, s, u, speed, scale):
    env = hi.make_line(ARM, SEED, STEPS, "harsh")
    o, _ = env.reset(seed=s, options={"desired_goal": np.array([speed, 0, 0, u, u, u], np.float32)})
    env._bias = {"joint_pos": np.zeros(env.num_joints, np.float32), "gyro": np.zeros(3, np.float32), "gravity": rs.G_BIAS.copy()}
    idx = -(len(env.cost_names) + 1); prev = np.radians(sc.yaw(env.data.qpos[3:7])); head = 0.0
    set_h = lambda o: o["observation"].__setitem__(idx, float(np.clip(env.heading_scale * (head + np.radians(OFFSET)), -env.heading_clip, env.heading_clip)))
    set_h(o); x0 = float(env.data.qpos[0]); T, fell = [], None
    for k in range(STEPS):
        o, _, term, trunc, _ = env.step(scale * np.asarray(policy(o), np.float32))
        y = np.radians(sc.yaw(env.data.qpos[3:7])); head += float(np.angle(np.exp(1j * (y - prev)))); prev = y; set_h(o)
        T.append(env.data.ctrl[env.actuator_ids].copy())
        if term:
            fell = (k + 1) * 0.02; break
        if trunc:
            break
    fwd = float(env.data.qpos[0]) - x0; env.close(); T = np.array(T)
    sh = [float(rs.band(T[a:a + 100]).mean() * 180 / np.pi) for a in range(100, len(T) - 99, 100)]
    return dict(seed=s, fell_at_s=fell, forward=fwd, direction_deg=float(np.degrees(head)), cmd_shake=float(np.mean(sh)) if sh else None)


u, speed, scale = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
policy, _ = rs.load_policy(f"{rs.R}/checkpoints/fast_{rs.run_name(ARM)}_20261102_seed{SEED}/seed_{SEED}/sb3_her_final.pt")
rows = [walk(policy, s, u, speed, scale) for s in range(9970, 9980)]
up = [r for r in rows if r["fell_at_s"] is None]
res = dict(u=u, speed=speed, scale=scale, walks=rows, upright=len(up), mean_fall_s=float(np.mean([r["fell_at_s"] for r in rows if r["fell_at_s"]])) if len(up) < 10 else None,
           forward_up=float(np.mean([r["forward"] for r in up])) if up else None, shake_up=float(np.mean([r["cmd_shake"] for r in up if r["cmd_shake"]])) if up else None,
           direction_up=float(np.median(np.abs([r["direction_deg"] for r in up]))) if up else None)
os.makedirs(f"{V}/sweep", exist_ok=True); json.dump(res, open(f"{V}/sweep/u{u:g}_v{speed:g}_a{scale:g}.json", "w"))
f = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"
print(f"u {u:g} speed {speed:g} scale {scale:g}: up {len(up)}/10 (falls at {f(res['mean_fall_s'], 1)} s); forward {f(res['forward_up'])} m; shake {f(res['shake_up'], 3)} deg; |direction| {f(res['direction_up'], 1)} deg", flush=True)
