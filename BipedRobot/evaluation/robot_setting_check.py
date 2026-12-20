"""(ROUND 27 S4) The robot setting on the strict robot-like line: u 0, 0.08 m/s, actions x 0.9, heading as trained; adapted from dial_robust_eval.py. Line as
robot_settings_sweep.py / heading_integral_eval.py LINE harsh: robot-like servo on the aligned meshes, sensor offset, duty 0.65, 40 ms delay, in-loop
gear play 1.75 deg; 0.1 m/s; 20-s walks on seeds 9980-9989. Usage: dial_robust_eval.py ARM SEED -> dial/<arm>_s<seed>.json. CPU only, one thread."""
import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import torch
torch.set_num_threads(1)
V = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V)
import heading_integral_eval as hi  # noqa: E402
rs = hi.rs
STEPS, WALKS = 1000, range(9970, 9980)
arm, seed = sys.argv[1], int(sys.argv[2])
policy, _ = rs.load_policy(f"{rs.R}/checkpoints/fast_{rs.run_name(arm)}_20261102_seed{seed}/seed_{seed}/sb3_her_final.pt")
res = dict(arm=arm, seed=seed, line="strict robot-like (harsh)", walks=list(WALKS), settings={})
for u in (0.0,):
    up, fwd = 0, []
    for s in WALKS:
        env = hi.make_line(arm, seed, STEPS, "harsh")
        o, _ = env.reset(seed=s, options={"desired_goal": np.array([0.08, 0, 0, u, u, u], np.float32)})
        env._bias = {"joint_pos": np.zeros(env.num_joints, np.float32), "gyro": np.zeros(3, np.float32), "gravity": rs.G_BIAS.copy()}
        x0, fell = float(env.data.qpos[0]), False
        for k in range(STEPS):
            o, _, term, trunc, _ = env.step(0.9 * np.asarray(policy(o), np.float32))
            if term:
                fell = True; break
            if trunc:
                break
        up += not fell; fwd.append(float(env.data.qpos[0]) - x0) if not fell else None; env.close()
    res["settings"][f"u{u:g}"] = dict(upright=up, forward_up=float(np.mean(fwd)) if fwd else None)
os.makedirs(f"{V}/robotset", exist_ok=True); json.dump(res, open(f"{V}/robotset/{arm}_s{seed}.json", "w"))
print(arm, seed, {k: v["upright"] for k, v in res["settings"].items()}, flush=True)
