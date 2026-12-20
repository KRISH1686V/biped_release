"""Robot-like line (WORKING_RULES 13 Nov 09:01) and the budget-knob switch (registered 16 Nov), simulator only, CPU only. 16 Nov 2026.
Line: fitted servo, zoh delay 20 ms, deadband 0.5 deg, duty 0.65, gravity-sensor offset 6 deg forward and 5 deg right, no per-walk randomisation,
sensor noise per step as trained, command 0.1 m/s, test seeds 9800-9809.
Usage: robotline_switch.py check ARM SEED            10 walks of 10 s at u 0.5
       robotline_switch.py switch ARM SEED U0 U1     10 walks of 20 s, budget switched from U0 to U1 at 10 s
Prints one JSON line."""
import copy, json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); V = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V)
from BipedRobot.evaluation_suite_v2 import load_env_config  # noqa: E402
from budget_eval import LoggedEnv  # noqa: E402
from survive_eval import load_policy  # noqa: E402
torch.set_num_threads(1)
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED0, WALKS, CMD = 9800, 10, 0.1
PITCH, ROLL = np.radians(6.0), np.radians(5.0)  # forward (nose down) and right (right side down)
# projected gravity in the body frame (x forward, y left, z up) of a body pitched nose-down by PITCH, then rolled right side down by ROLL
G_TILT = np.array([np.sin(PITCH), -np.sin(ROLL) * np.cos(PITCH), -np.cos(ROLL) * np.cos(PITCH)])
G_BIAS = (G_TILT - np.array([0.0, 0.0, -1.0])).astype(np.float32)


def cfg_of(arm, seed):
    return copy.deepcopy(load_env_config(f"{R}/runs/fast_{run_name(arm)}_20261102_seed{seed}/seed_{seed}/resolved_config.yaml"))


def line_cfg(arm, seed, steps):
    cfg = cfg_of(arm, seed)
    ref = cfg_of("r18b", 11)  # the fitted servo physics, the same for every policy on this line
    for k in ("backlash_deadband", "servo_lag_tau", "enable_backlash"):
        if k in ref.get("actuator", {}):
            cfg.setdefault("actuator", {})[k] = ref["actuator"][k]
    for k in ("servo_model", "servo_curve", "duty_range", "delay_mode"):
        if k in ref.get("validity", {}):
            cfg.setdefault("validity", {})[k] = copy.deepcopy(ref["validity"][k])
    sm = cfg["validity"].get("servo_model")
    if sm and "armature_range" in sm:
        sm["armature_range"] = [sm["armature"], sm["armature"]]
    cfg["realism"], cfg["push_enabled"], cfg["max_episode_steps"] = "medium", False, steps
    cfg.setdefault("shaping", {})["reset_velocity"] = False
    cfg.setdefault("domain_randomization", {})["enabled"] = False
    return cfg


def run_name(arm):
    """19 Nov 2026: a full run name (deploylong7m..., deploylong21m...) is used as is; a short arm (r18b) gets the 7.2M prefix, as before."""
    return arm if arm.startswith("deploylong") else f"deploylong7m{arm}"


def make_env(arm, seed, steps):
    env = LoggedEnv(config=line_cfg(arm, seed, steps), render_mode=None)
    env.reward_mode, env.push_enabled, env.log = "track", False, []
    # realism "medium" (HERLocoEnv) forces domain randomisation on and the command deadband off; this line has no randomisation and the 0.5 deg deadband
    env.dr_enabled = False
    env.enable_backlash, env.backlash_deadband = True, float(line_cfg(arm, seed, steps)["actuator"]["backlash_deadband"])
    # with randomisation off the floor keeps the model's friction (1.0), outside training (nominal x 0.25-0.8): fix it at the middle of that range
    # (HERLocoEnv.reset copies _nominal_geom_friction back when randomisation is off, so the line's value goes there)
    f = env.floor_geom_id
    env._nominal_geom_friction = env._nominal_geom_friction.copy()
    env._nominal_geom_friction[f, 0] *= 0.525
    env.model.geom_friction[f, 0] = env._nominal_geom_friction[f, 0]
    env.enable_delay, env.delay_range, env.nominal_delay = True, (0.02, 0.02), 0.02
    env.duty_range = (0.65, 0.65)
    env._bias_cfg = {}  # no random biases; the fixed gravity offset is set after each reset
    return env


def band(x, lo=5, hi=25):
    X = np.fft.rfft(x - x.mean(), axis=0); f = np.fft.rfftfreq(len(x), 0.02); m = (f >= lo) & (f <= hi)
    return np.sqrt((np.abs(X[m]) ** 2).sum(axis=0) * 2) / len(x)


def walk(env, policy, s, u0, u1=None, k_switch=None, steps=500, frames=None, rend=None, cam=None):
    goal = np.array([CMD, 0, 0, *u0], np.float32)
    o, _ = env.reset(seed=s, options={"desired_goal": goal})
    n = env.num_joints
    env._bias = {"joint_pos": np.zeros(n, np.float32), "gyro": np.zeros(3, np.float32), "gravity": G_BIAS.copy()}
    X, Q, T, C, U = [], [], [], [], []
    fell = False
    for k in range(steps):
        if k_switch is not None and k == k_switch:
            env.set_budget(np.asarray(u1, np.float32))
            o["desired_goal"] = np.concatenate((o["desired_goal"][:3], np.asarray(u1, np.float32))).astype(np.float32)
        o, _, term, trunc, info = env.step(np.asarray(policy(o), np.float32))
        X.append(float(env.data.qpos[0])); Q.append(env.data.qpos[env.joint_qpos_adrs].copy()); T.append(env.data.ctrl[env.actuator_ids].copy())
        C.append(np.asarray(info["budget_cost"], np.float64)); U.append(float(o["desired_goal"][3]))
        if frames is not None:
            cam.lookat[:] = (float(env.data.qpos[0]), float(env.data.qpos[1]), 0.12)
            rend.update_scene(env.data, camera=cam); frames.append(rend.render().copy())
        if term:
            fell = True; break
        if trunc:
            break
    return dict(fell=fell, X=np.array(X), Q=np.array(Q), T=np.array(T), C=np.array(C), U=np.array(U))


def seg(w, a, b):
    """Metrics over control steps [a, b): speed, measured-joint and commanded shake (deg), mean cost per step."""
    if len(w["X"]) < b:
        return None
    return dict(speed=float((w["X"][b - 1] - w["X"][a]) / ((b - 1 - a) * 0.02)), joint_shake=float(np.degrees(band(w["Q"][a:b])).mean()),
                cmd_shake=float(np.degrees(band(w["T"][a:b])).mean()), cost=w["C"][a:b].mean(axis=0).tolist())


def summarize(rows):
    rows = [r for r in rows if r is not None]
    if not rows:
        return None
    return dict(n=len(rows), speed=float(np.mean([r["speed"] for r in rows])), joint_shake=float(np.mean([r["joint_shake"] for r in rows])),
                cmd_shake=float(np.mean([r["cmd_shake"] for r in rows])), cost=np.mean([r["cost"] for r in rows], axis=0).tolist())


def main():
    mode, arm, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    policy, steps_trained = load_policy(f"{R}/checkpoints/fast_{run_name(arm)}_20261102_seed{seed}/seed_{seed}/sb3_her_final.pt")
    if mode == "check":
        env = make_env(arm, seed, 500)
        ws = [walk(env, policy, s, [0.5] * 3, steps=500) for s in range(SEED0, SEED0 + WALKS)]
        up = sum(not w["fell"] for w in ws)
        out = dict(mode=mode, arm=arm, seed=seed, u=0.5, walks=WALKS, up=up, steps_100_500=summarize([seg(w, 100, 500) for w in ws if not w["fell"]]))
    else:
        u0, u1 = float(sys.argv[4]), float(sys.argv[5])
        env = make_env(arm, seed, 1000)
        ws = [walk(env, policy, s, [u0] * 3, [u1] * 3, 500, steps=1000) for s in range(SEED0, SEED0 + WALKS)]
        up = sum(not w["fell"] for w in ws)
        ok = [w for w in ws if not w["fell"]]
        out = dict(mode=mode, arm=arm, seed=seed, u0=u0, u1=u1, walks=WALKS, up=up, before_2_10s=summarize([seg(w, 100, 500) for w in ok]),
                   after_12_20s=summarize([seg(w, 600, 1000) for w in ok]))
    env.close()
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
