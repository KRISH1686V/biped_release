"""Check an exported robot policy (.npz) against the trained network: drive the robot-like env with the trained policy and compare run_policy.PolicyCore's
action on the same full observation, every step. Usage: export_check.py ARM SEED NPZ [STEPS]. 25 Nov 2026. CPU only."""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
V = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, f"{V}/hardware_tests")
import robotline_switch as rs  # noqa: E402
from run_policy import PolicyCore  # noqa: E402
from BipedRobot.fast.collector import flatten_obs  # noqa: E402

arm, seed, npz = sys.argv[1], int(sys.argv[2]), sys.argv[3]
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 450
policy, _ = rs.load_policy(f"{rs.R}/checkpoints/fast_{rs.run_name(arm)}_20261102_seed{seed}/seed_{seed}/sb3_her_final.pt")
core = PolicyCore(npz)
env = rs.make_env(arm, seed, steps)
o, _ = env.reset(seed=9301, options={"desired_goal": np.array([rs.CMD, 0, 0, 0.5, 0.5, 0.5], np.float32)})
worst, n = 0.0, 0
for k in range(steps):
    a = np.asarray(policy(o), np.float32)
    b = core.policy_action(flatten_obs(o).astype(np.float32))
    worst = max(worst, float(np.abs(a - b).max())); n += 1
    o, _, term, trunc, _ = env.step(a)
    if term or trunc:
        break
env.close()
print(f"{arm} s{seed} {os.path.basename(npz)}: {n} steps, largest action difference {worst:.1e}")
