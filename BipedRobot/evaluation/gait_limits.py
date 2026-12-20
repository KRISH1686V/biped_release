"""Owner's 8 Nov gait limits on a policy (WORKING_RULES 8 Nov 16:08 and the target lines after it): foot gap (env.stance_width_now) over every control step
after the first second, 1st percentile >= 80 mm and 99th <= 120 mm; torso angle from vertical, 99th percentile <= 10 deg and worst <= 20 deg. Robot-like line
on the owner's aligned meshes with the measured sensor offset, 0.1 m/s, 20-s walks on new seeds 9900-9909 at u 1, 0.5, 0 (as straight_check.py).
Also step frequency, mean speed and the share of steps inside 80-120 mm. Simulator only, CPU only. Usage: gait_limits.py ARM:SEED ...  26 Nov 2026."""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
V = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V)
import straight_check as sc  # noqa: E402  (sets the aligned meshes)
rs = sc.rs
STEPS = 1000


def walk(policy, arm, seed, s, u):
    env = rs.make_env(arm, seed, STEPS)
    o, _ = env.reset(seed=s, options={"desired_goal": np.array([rs.CMD, 0, 0, u, u, u], np.float32)})
    env._bias = {"joint_pos": np.zeros(env.num_joints, np.float32), "gyro": np.zeros(3, np.float32), "gravity": rs.G_BIAS.copy()}
    gap, tilt, td, x0, fell = [], [], 0, float(env.data.qpos[0]), False
    for k in range(STEPS):
        o, _, term, trunc, info = env.step(np.asarray(policy(o), np.float32))
        if k >= 50:
            gap.append(env.stance_width_now()); tilt.append(float(np.degrees(np.arccos(np.clip(env.data.xmat[env.torso_body_id][8], -1, 1)))))
            td += int(np.sum(info.get("touchdown_events", 0)))
        if term:
            fell = True; break
        if trunc:
            break
    dist = float(env.data.qpos[0]) - x0; env.close()
    return dict(fell=fell, gap=np.array(gap) * 1000, tilt=np.array(tilt), steps_per_s=td / max(len(gap) * 0.02, 1e-9), speed=dist / ((k + 1) * 0.02))


for spec in sys.argv[1:]:
    arm, seed = spec.split(":"); seed = int(seed)
    policy, _ = rs.load_policy(f"{rs.R}/checkpoints/fast_{rs.run_name(arm)}_20261102_seed{seed}/seed_{seed}/sb3_her_final.pt")
    for u in (1.0, 0.5, 0.0):
        W = [walk(policy, arm, seed, s, u) for s in sc.WALKS]
        g = np.concatenate([w["gap"] for w in W]); t = np.concatenate([w["tilt"] for w in W])
        p1, p99, inb = np.percentile(g, 1), np.percentile(g, 99), np.mean((g >= 80) & (g <= 120))
        t99, tmax = np.percentile(t, 99), t.max()
        ok = p1 >= 80 and p99 <= 120 and t99 <= 10 and tmax <= 20
        print(f"{arm} s{seed} u {u:g}: up {sum(not w['fell'] for w in W)}/10; foot gap p1 {p1:.0f} / p99 {p99:.0f} mm (min {g.min():.0f}, max {g.max():.0f}; {inb:.0%} of steps in 80-120); "
              f"torso tilt p99 {t99:.1f}, worst {tmax:.1f} deg; {np.mean([w['steps_per_s'] for w in W]):.2f} steps/s; speed {np.mean([w['speed'] for w in W]):.3f} m/s  -> {'WITHIN' if ok else 'OUTSIDE'} the 8 Nov limits", flush=True)
