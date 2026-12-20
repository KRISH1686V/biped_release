"""(SPLIT, registered 28 Nov 17:58) Which part of the strict robot-like line makes a policy fall at loose knobs. As dial_robust_eval.py (same seeds
9980-9989, 20-s walks, 0.1 m/s, u 1 / 0.5 / 0, policy as trained), on one of two lines that each take half of the strict line:
  delay  robot-like line with a 40-ms delay (was 20 ms); the 0.5-deg command deadband kept, no in-loop gear play
  play   robot-like line with in-loop gear play 1.75 deg (command deadband off, as the strict line); 20-ms delay
  harsh  both (the strict line itself, as heading_integral_eval.make_line), for a check against DIAL
Usage: strict_split_eval.py LINE [ARM SEED]  (default r18bGcaps 11)  ->  split/<arm>_s<seed>_<line>.json. CPU only, one thread."""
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
STEPS, WALKS = 1000, range(9980, 9990)
line = sys.argv[1]
arm = sys.argv[2] if len(sys.argv) > 2 else "r18bGcaps"
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 11
assert line in ("delay", "play", "harsh"), line


def make(arm, seed):
    if line == "harsh":
        return hi.make_line(arm, seed, STEPS, "harsh")
    hi.PLAY.clear()
    if line == "play":
        hi.PLAY.update(deg=[1.75, 1.75], stiffness=80.0, damping=1.0, motor_inertia=0.0234, link_armature=0.005)
    env = rs.make_env(arm, seed, STEPS)  # the robot-like line: 20 ms, deadband 0.5 deg, duty 0.65
    if line == "play":
        env._play_on = True; env.enable_backlash = False
    else:
        env.enable_delay, env.delay_range, env.nominal_delay = True, (0.04, 0.04), 0.04
    return env


policy, _ = rs.load_policy(f"{rs.R}/checkpoints/fast_{rs.run_name(arm)}_20261102_seed{seed}/seed_{seed}/sb3_her_final.pt")
res = dict(arm=arm, seed=seed, line=line, walks=list(WALKS), settings={})
for u in (1.0, 0.5, 0.0):
    up, fwd, fell_at = 0, [], []
    for s in WALKS:
        env = make(arm, seed)
        if s == WALKS[0] and u == 1.0:
            res["check"] = dict(play_on=bool(getattr(env, "_play_on", False)), deadband=bool(env.enable_backlash), delay=float(env.nominal_delay),
                                duty=list(env.duty_range))
        o, _ = env.reset(seed=s, options={"desired_goal": np.array([rs.CMD, 0, 0, u, u, u], np.float32)})
        env._bias = {"joint_pos": np.zeros(env.num_joints, np.float32), "gyro": np.zeros(3, np.float32), "gravity": rs.G_BIAS.copy()}
        x0, fell = float(env.data.qpos[0]), False
        for k in range(STEPS):
            o, _, term, trunc, _ = env.step(np.asarray(policy(o), np.float32))
            if term:
                fell = True; fell_at.append((k + 1) * 0.02); break
            if trunc:
                break
        up += not fell
        if not fell:
            fwd.append(float(env.data.qpos[0]) - x0)
        env.close()
    res["settings"][f"u{u:g}"] = dict(upright=up, forward_up=float(np.mean(fwd)) if fwd else None, fell_at_s=fell_at)
os.makedirs(f"{V}/split", exist_ok=True)
json.dump(res, open(f"{V}/split/{arm}_s{seed}_{line}.json", "w"), indent=1)
print(arm, seed, line, res["check"], {k: v["upright"] for k, v in res["settings"].items()}, flush=True)
