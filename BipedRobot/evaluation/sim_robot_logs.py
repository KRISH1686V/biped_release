"""Simulated stand-ins for the robot's knob-test runs (27 Nov 2026), written in run_policy.py's exact format (log.csv with LOG_COLUMNS, summary.json
with stage, budget, budget_switch, policy file and sha), so the robot analysis (robot_dial_analysis.py, robot_heading.py) can be run end to end before
the robot test, and so the simulator's prediction is in the same units as the robot result. The policy runs in the simulator on LINE (robot: the
robot-like line; harsh: plus 40 ms and 1.75 deg gear play), free walking (no harness), 0.1 m/s, 15 s, knob switched at 7 s.
Usage: sim_robot_logs.py ARM SEED NPZ OUTDIR LINE   -> OUTDIR/sim_<line>_<dir>_<walk>/ for 3 walks each way (1 -> 0 and 0 -> 1)."""
import hashlib, json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(1)
V = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V); sys.path.insert(0, f"{V}/hardware_tests")
import heading_integral_eval as hi  # noqa: E402
import run_policy as rp  # noqa: E402  (LOG_COLUMNS, the runner's log format)
rs, sc = hi.rs, hi.sc
HZ, SECONDS, SWITCH_S = 50, 15.0, 7.0


def run(policy, arm, seed, line, u0, u1, walk):
    steps, k_sw = int(SECONDS * HZ), int(SWITCH_S * HZ)
    env = hi.make_line(arm, seed, steps, line)
    o, _ = env.reset(seed=walk, options={"desired_goal": np.array([rs.CMD, 0, 0, *u0], np.float32)})
    env._bias = {"joint_pos": np.zeros(env.num_joints, np.float32), "gyro": np.zeros(3, np.float32), "gravity": rs.G_BIAS.copy()}
    qa, va = env.joint_qpos_adrs, env.joint_dof_adrs
    prev = np.radians(sc.yaw(env.data.qpos[3:7])); head = 0.0; rows, stopped = [], None
    for k in range(steps):
        if k == k_sw:
            env.set_budget(np.asarray(u1, np.float32))
            o["desired_goal"] = np.concatenate((o["desired_goal"][:3], np.asarray(u1, np.float32))).astype(np.float32)
        a = np.asarray(policy(o), np.float32)
        o, _, term, trunc, _ = env.step(a)
        y = np.radians(sc.yaw(env.data.qpos[3:7])); head += float(np.angle(np.exp(1j * (y - prev)))); prev = y
        q = np.array([env.data.qpos[j] for j in qa]); qd = np.array([env.data.qvel[j] for j in va])
        gyro = np.asarray(env.data.qvel[3:6], float); grav = np.asarray(env._get_projected_gravity(), float)
        rows.append([k / HZ, 1000.0 / HZ, 1.0, *a, *env.data.ctrl[env.actuator_ids], *q, *qd, *gyro, *grav, 12.0, 35.0, 5.0, 0, head])
        if term:
            stopped = "fell (simulator)"; break
    env.close()
    return np.array(rows), stopped


def main():
    arm, seed, npz, outdir, line = sys.argv[1], int(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), sys.argv[5]
    policy, _ = rs.load_policy(f"{rs.R}/checkpoints/fast_{rs.run_name(arm)}_20261102_seed{seed}/seed_{seed}/sb3_her_final.pt")
    sha = hashlib.sha256(Path(npz).read_bytes()).hexdigest()
    for name, u0, u1 in (("tighten", [1.0] * 3, [0.0] * 3), ("loosen", [0.0] * 3, [1.0] * 3)):
        for walk in (9990, 9991, 9992):
            data, stopped = run(policy, arm, seed, line, u0, u1, walk)
            d = outdir / f"sim_{line}_{name}_{walk}"; d.mkdir(parents=True, exist_ok=True)
            assert data.shape[1] == len(rp.LOG_COLUMNS), (data.shape, len(rp.LOG_COLUMNS))
            np.savetxt(d / "log.csv", data, delimiter=",", header=",".join(rp.LOG_COLUMNS), comments="", fmt="%.5f")
            meta = dict(started="simulated", stage="ground", simulated=True, line=line, speed=rs.CMD, budget=u0, seconds=SECONDS, policy_file=str(Path(npz).resolve()),
                        policy_file_sha256=sha, heading_input="summed gyro", stopped=stopped,
                        budget_switch=dict(at_s=SWITCH_S, at_step=int(SWITCH_S * HZ), u=u1))
            (d / "summary.json").write_text(json.dumps(meta, indent=1))
            print(d.name, "rows", len(data), "stopped", stopped, flush=True)


if __name__ == "__main__":
    main()
