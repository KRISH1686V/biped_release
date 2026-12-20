"""Select best Stage-2 r18bGRcapsftA2W90CATMIN seed (11-13), run OFF-protocol comparison vs walker_main, and export walker_cat.npz."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
V = Path(__file__).resolve().parent
PY = sys.executable
ARM = "r18bGRcapsftA2W90CATMIN"
SEEDS = (11, 12, 13)
CPU_ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

candidates = []
for s in SEEDS:
    lim_p = V / f"gaitlim/{ARM}_s{s}.txt"
    dial_p = V / f"dial/logs/{ARM}_s{s}.log"
    chk_p = V / f"gaitcheck/{ARM}_s{s}_robot.log"
    if not (lim_p.exists() and dial_p.exists() and chk_p.exists()):
        continue
    dial_txt = dial_p.read_text()
    gait_txt = lim_p.read_text()
    chk_txt = chk_p.read_text()
    m_dial = re.search(r"'u1':\s*(\d+)", dial_txt)
    m_gap = re.search(r"foot gap p1\s+(\d+)", gait_txt)
    within = "WITHIN the 8 Nov limits" in gait_txt.splitlines()[0]
    strict_u1 = int(m_dial.group(1)) if m_dial else -1
    gap_p1 = int(m_gap.group(1)) if m_gap else -1
    candidates.append((within, strict_u1, gap_p1, s, gait_txt.splitlines()[0], chk_txt.strip()))
    print(f"seed {s}: within_L1={within} strict_u1={strict_u1}/10 gap_p1={gap_p1} mm")

best = max(candidates, key=lambda x: (x[0], x[1], x[2]))
seed = best[3]
print(f"\nSELECTED BEST CATMIN SEED: {seed} (within_L1={best[0]}, strict_u1={best[1]}/10, gap_p1={best[2]} mm)")

h0 = json.loads((V / f"hest/{ARM}_s{seed}_true_9800_robot_off0.json").read_text())
hs = [w["heading_end"] for w in h0["settings"]["u1"]["walks"] if w.get("fell_at_s") is None]
off = round(float(np.mean(hs)), 2) if hs else 0.0
print(f"Fitted mean IMU heading offset on 9800-9809 (u=1): {off:+.2f} deg")

if not list((V / "hest").glob(f"{ARM}_s{seed}_true_9960_robot_off*.json")):
    subprocess.run([PY, str(V / "heading_estimate_eval.py"), ARM, str(seed), "true", "9960", "60", "robot", str(off)], check=True, env=CPU_ENV)
for cmd in ("0.1", "0.08", "0.06", "0.04"):
    rcomp_p = V / f"rcomp/{ARM}_s{seed}_u1_v{cmd}_robot.json"
    if not rcomp_p.exists():
        subprocess.run([PY, str(V / "robot_compare_eval.py"), "walk", ARM, str(seed), "1", cmd, str(off), "robot"], check=True, env=CPU_ENV)

off_files = [str(V / f"rcomp/{ARM}_s{seed}_u1_v{cmd}_robot.json") for cmd in ("0.1", "0.08", "0.06", "0.04")]
main_file = str(V / "rcomp/r18bGRcapsftA2W90_s13_u0_v0.1_robot.json")
print("\n=== walker_main (u=0) vs CaT (u=0 specialist) comparison ===")
subprocess.run([PY, str(V / "robot_compare_eval.py"), "test", main_file, *off_files], check=True, env=CPU_ENV)

hw = V / "hardware_tests"
N2 = f"fast_deploylong7m{ARM}_20261102_seed{seed}"
ckpt = str(R / f"checkpoints/{N2}/seed_{seed}/sb3_her_final.pt")
cfg = str(R / f"runs/{N2}/seed_{seed}/resolved_config.yaml")
out_dir = Path(__file__).resolve().parents[2] / "robot_runner/policies"
cat_npz = out_dir / "walker_cat.npz"
cat_rep = out_dir / "walker_cat_replay.npz"
subprocess.run([PY, str(hw / "export_policy.py"), ckpt, cfg, str(cat_npz)], check=True, env=CPU_ENV)
rep_res = subprocess.run([PY, str(hw / "export_replay.py"), str(cat_npz), ckpt, cfg, str(cat_rep), "0.1", "10"], env=CPU_ENV)
if rep_res.returncode != 0:
    print("export_replay.py exited non-zero at u=0.5 (CaT specialist trained at u=1); recording replay at u=1.0...")
    import copy
    import torch
    sys.path.insert(0, str(R.parent))
    from BipedRobot.evaluation_suite_v2 import load_env_config
    from BipedRobot.fast.collector import env_class, flatten_obs
    from BipedRobot.fast.nets import actor_from_checkpoint
    ecfg = copy.deepcopy(load_env_config(cfg))
    ecfg["realism"], ecfg["push_enabled"], ecfg["max_episode_steps"] = "medium", False, 510
    ecfg.setdefault("shaping", {})["reset_velocity"] = False
    env = env_class(ecfg)(config=ecfg, render_mode=None)
    env.reward_mode = "track"
    actor = actor_from_checkpoint(torch.load(ckpt, map_location="cpu")).eval()
    o, _ = env.reset(seed=9301, options={"desired_goal": np.array([0.1, 0, 0, 1.0, 1.0, 1.0], np.float32)})
    target, q_sim = [], []
    for _ in range(500):
        action = actor.deterministic(torch.as_tensor(flatten_obs(o))[None])[0].detach().numpy()
        o, _, term, trunc, _ = env.step(action)
        if term or trunc:
            env.close()
            sys.exit(f"walker_cat fell even at u=1.0 during replay after {len(target)/50:.1f} s")
        target.append(env._action_to_target(env._action_filter_state).copy())
        q_sim.append(env.data.qpos[env.joint_qpos_adrs].copy())
    z = np.load(cat_npz, allow_pickle=False)
    np.savez(cat_rep, target=np.array(target, np.float32), q_sim=np.array(q_sim, np.float32), dt=np.float64(env.dt), servo_names=z["servo_names"], command=np.float64(0.1), checkpoint=str(ckpt))
    print(f"wrote {cat_rep} at u=1.0: {len(target)} steps at {env.dt} s")
    env.close()

sys.path.insert(0, str(out_dir))
from run_policy import PolicyCore
core = PolicyCore(str(cat_npz))
act, tgt = core.step(
    np.zeros(12, np.float32),
    np.zeros(12, np.float32),
    np.zeros(3, np.float32),
    np.array([0.0, 0.0, -1.0], np.float32),
    np.array([0.1, 0.0, 0.0], np.float32),
    np.array([1.0, 1.0, 1.0], np.float32),
)
import hashlib
cat_sha = hashlib.sha256(cat_npz.read_bytes()).hexdigest()[:12]
rep_sha = hashlib.sha256(cat_rep.read_bytes()).hexdigest()[:12]
rep_z = np.load(cat_rep, allow_pickle=False)
print(f"Verified PolicyCore(walker_cat.npz) step -> act {act.shape} [{act.min():.3f}, {act.max():.3f}], tgt {tgt.shape}")
print(f"Hashes: walker_cat.npz={cat_sha}, walker_cat_replay.npz={rep_sha} ({len(rep_z['target'])} steps)")
print(f"\nExported {cat_npz} (use --budget 1,1,1 --heading-source imu --heading-offset-deg {off})")
