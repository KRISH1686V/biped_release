"""Records a policy's commanded joint targets in the simulator, for run_policy.py --stage replay on the robot: the same targets, open loop, feet on the floor, harness on, then measured against simulated angles. Runs on the workstation.

Usage: export_replay.py POLICY_NPZ CHECKPOINT_PT RESOLVED_CONFIG OUT_NPZ [COMMAND_M_S] [SECONDS]   (defaults 0.0 and 10; medium realism, mid budget, seed 9301). Written 8 Nov 2026."""
import copy
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from BipedRobot.evaluation_suite_v2 import load_env_config  # noqa: E402
from BipedRobot.fast.collector import env_class, flatten_obs  # noqa: E402
from BipedRobot.fast.nets import actor_from_checkpoint  # noqa: E402


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) < 4:
        sys.exit(__doc__)
    npz, ckpt, resolved, out = a[:4]
    cmd = float(a[4]) if len(a) > 4 else 0.0
    seconds = float(a[5]) if len(a) > 5 else 10.0
    cfg = copy.deepcopy(load_env_config(resolved))
    cfg["realism"], cfg["push_enabled"], cfg["max_episode_steps"] = "medium", False, int(seconds * 50) + 10
    cfg.setdefault("shaping", {})["reset_velocity"] = False
    env = env_class(cfg)(config=cfg, render_mode=None)
    env.reward_mode = "track"
    actor = actor_from_checkpoint(torch.load(ckpt, map_location="cpu")).eval()
    o, _ = env.reset(seed=9301, options={"desired_goal": np.array([cmd, 0, 0, 0.5, 0.5, 0.5], np.float32)})
    target, q_sim = [], []
    for _ in range(int(seconds * 50)):
        action = actor.deterministic(torch.as_tensor(flatten_obs(o))[None])[0].detach().numpy()
        o, _, term, trunc, _ = env.step(action)
        if term or trunc:
            sys.exit(f"the policy fell in the simulator after {len(target) / 50:.1f} s; nothing written")
        target.append(env._action_to_target(env._action_filter_state).copy())
        q_sim.append(env.data.qpos[env.joint_qpos_adrs].copy())
    z = np.load(npz, allow_pickle=False)
    np.savez(out, target=np.array(target, np.float32), q_sim=np.array(q_sim, np.float32), dt=np.float64(env.dt), servo_names=z["servo_names"], command=np.float64(cmd), checkpoint=str(ckpt))
    print(f"wrote {out}: {len(target)} steps at {env.dt} s, command {cmd} m/s; largest target move {np.degrees(np.ptp(np.array(target), axis=0)).max():.0f} deg")
    env.close()


if __name__ == "__main__":
    main()
