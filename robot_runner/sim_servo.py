"""The robot script's step and sine tests, run in the simulator with a chosen servo model, beside the real robot's numbers.

Same procedures as test_step and test_track in robot_test.py, on the right leg, one joint at a time, robot held in the air (huge base inertia),
domain randomisation off. Positions are read at every physics substep for the step test, and just before each 50 Hz command for the sine test,
as on the robot. The real numbers are the medians of the 6 Nov 2026 runs with the fast settings (speed 3400, accel 254).

Usage: sim_servo.py CONFIG OUT_JSON [validity.servo_planner as JSON or "off"] [delay_ms] [servo_lag_tau_ms] [backlash_deg] [real set] [kv scale] [duty]
real set: capped (default; 6 Nov 14:18-14:26, cap 50, fast settings) or free (6 Nov 16:14-16:29, cap cleared, speed 3400, accel 0; the sine is r_hip_yaw only).
kv scale multiplies the position actuators' damping, to stand in for the servos' stored D gain.
"""
import copy
import json
import math
import statistics
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from BipedRobot.fast.collector import env_class  # noqa: E402
from BipedRobot.train_her_biped import build_env_config  # noqa: E402
from robot_test import analyze_step, analyze_track  # noqa: E402

JOINTS = ["r_hip_z", "r_hip_x", "r_hip_y", "r_knee", "r_ankle_y", "r_ankle_x"]
FREQS = (1.0, 2.0, 3.0)
STEPS_PER_RAD = 4096 / (2 * math.pi)
REAL_SETS = {
    "capped": {"step": {"dead_ms": 68.7, "t63_ms": 154.1, "t90_ms": 204.8},
               "track": {"1.0": {"gain": 0.968, "lag_ms": 85.1}, "2.0": {"gain": 0.715, "lag_ms": 205.0}, "3.0": {"gain": 0.328, "lag_ms": 194.7}}},
    "free": {"step": {"dead_ms": 21.6, "t63_ms": 51.2, "t90_ms": 101.1}, "step10": {"dead_ms": 25.7, "t63_ms": 74.2, "t90_ms": 116.2},
             "track": {"1.0": {"gain": 0.979, "lag_ms": 54.7}, "2.0": {"gain": 0.936, "lag_ms": 53.8}, "3.0": {"gain": 0.814, "lag_ms": 58.4}}},
}
REAL = REAL_SETS["capped"]


def hang(env, delay_s):
    env.reset(seed=1)
    env._active_delay = delay_s
    env._motor_strength_scale = np.ones(env.num_joints, dtype=np.float32)
    env.model.dof_armature[:6] = 1e6
    env.data.qpos[2] = 0.40
    env.data.qvel[:] = 0.0
    for i, adr in enumerate(env.joint_qpos_adrs):
        env.data.qpos[adr] = env.default_qpos[i]
    if getattr(env, "_planner_on", False):
        env._plan_p = env.data.qpos[env.joint_qpos_adrs].astype(np.float64)
        env._plan_v = np.zeros(env.num_joints)
        env._plan_a = env.planner_accel


def action_for(env, index, offset):
    span = env.jnt_max[index] - env.default_qpos[index] if offset >= 0 else env.default_qpos[index] - env.jnt_min[index]
    return offset / (env.action_range_fraction * span)


def step_test(env, index, amp, delay_s, dwell=0.6):
    """+amp, 0, -amp, 0 from the home pose, each held for dwell seconds, read at every physics substep."""
    hang(env, delay_s)
    action = np.zeros(env.num_joints, dtype=np.float32)
    for _ in range(int(0.5 / env.dt)):
        env.step(action)
    adr = env.joint_qpos_adrs[index]
    trace = []
    real_step = mujoco.mj_step

    def logged(m, d):
        real_step(m, d)
        trace.append(float(d.qpos[adr]))
    out = []
    mujoco.mj_step = logged
    try:
        for off in (amp, 0.0, -amp, 0.0):
            rest = float(env.data.qpos[adr])
            trace.clear()
            action[index] = action_for(env, index, off)
            for _ in range(int(round(dwell / env.dt))):
                env.step(action)
            t = [(k + 1) * env.sim_dt for k in range(len(trace))]
            target = env.default_qpos[index] + off
            out.append(analyze_step(t, [y * STEPS_PER_RAD for y in trace], rest * STEPS_PER_RAD, target * STEPS_PER_RAD))
    finally:
        mujoco.mj_step = real_step
    return {k: statistics.median([s[k] for s in out if s[k] is not None]) if any(s[k] is not None for s in out) else None for k in ("dead_ms", "t63_ms", "t90_ms", "overshoot_pct")}


def track_test(env, index, freq, amp, delay_s):
    hang(env, delay_s)
    settle = 1.0 / freq
    cycles = max(4, int(math.ceil(3.0 * freq)))
    n = int(round((settle + cycles / freq) / env.dt))
    t_all, cmd, pos = [], [], []
    action = np.zeros(env.num_joints, dtype=np.float32)
    for k in range(n):
        now = k * env.dt
        offset = min(1.0, now / settle) * amp * math.sin(2 * math.pi * freq * now)
        action[index] = action_for(env, index, offset)
        t_all.append(now)
        cmd.append(env.default_qpos[index] + offset)
        pos.append(float(env.data.qpos[env.joint_qpos_adrs[index]]))
        env.step(action)
    keep = [i for i, x in enumerate(t_all) if x >= settle]
    r = analyze_track([t_all[i] for i in keep], [cmd[i] for i in keep], [t_all[i] for i in keep], [pos[i] for i in keep], freq)
    if r["lag_ms"] is not None and r["lag_ms"] < 0:
        r["lag_ms"] += 1000.0 / freq  # one period behind, as the real 3 Hz numbers are read
    return r


def make_env(config_path, planner, delay_ms, tau_ms, backlash_deg):
    config = yaml.safe_load(Path(config_path).read_text())
    if planner == "off":
        config.get("validity", {}).pop("servo_planner", None)
    elif planner is not None:
        config.setdefault("validity", {})["servo_planner"] = planner
    if tau_ms is not None:
        config["actuator"]["servo_lag_tau"] = tau_ms / 1000.0
    if backlash_deg is not None:
        config["actuator"]["backlash_deadband"] = math.radians(backlash_deg)
    env_config = build_env_config(config, "full", False)
    for section in ("validity",):  # as fast/train.py does, so the env is the training env (ValidLocoEnv)
        if config.get(section):
            env_config[section] = copy.deepcopy(config[section])
    env_config["push_enabled"] = False
    env_config["domain_randomization"]["enabled"] = False
    env_config["shaping"]["action_filter"] = False  # the robot test sends targets straight to the servo
    env_config.get("validity", {}).pop("gait_ref", None)  # the test commands joints directly
    env_config.get("validity", {}).pop("clock_hz", None)
    env = env_class(env_config)(config=copy.deepcopy(env_config), render_mode=None)
    delay = delay_ms / 1000.0 if delay_ms is not None else float(env.nominal_delay)
    return env, delay


def run_all(env, delay, amp_deg=5.0, joints=JOINTS, step10=False, track_joints=None):
    amp = math.radians(amp_deg)
    per = {}
    for name in joints:
        i = JOINTS.index(name)
        per[name] = {"step": step_test(env, i, amp, delay)}
        if step10:
            per[name]["step10"] = step_test(env, i, math.radians(10.0), delay)
        if track_joints is None or name in track_joints:
            per[name]["track"] = {str(f): track_test(env, i, f, amp, delay) for f in FREQS}
    med = lambda xs: statistics.median([x for x in xs if x is not None]) if any(x is not None for x in xs) else None
    summary = {s: {k: med([per[n][s][k] for n in per]) for k in ("dead_ms", "t63_ms", "t90_ms", "overshoot_pct")} for s in ("step", "step10") if s in per[joints[0]]}
    summary["track"] = {str(f): {k: med([per[n]["track"][str(f)][k] for n in per if "track" in per[n]]) for k in ("gain", "lag_ms")} for f in FREQS}
    return summary, per


def mismatch(summary, real=None):
    """One number to rank servo models: step times in units of 20 ms, sine gain in units of 0.05 and lag in units of 20 ms."""
    real = real or REAL
    s = 0.0
    for st in ("step", "step10"):
        if st in real and st in summary:
            s += sum(abs(summary[st][k] - real[st][k]) / 20.0 for k in ("dead_ms", "t63_ms", "t90_ms") if summary[st][k] is not None)
    for f in real["track"]:
        s += abs(summary["track"][f]["gain"] - real["track"][f]["gain"]) / 0.05 + abs(summary["track"][f]["lag_ms"] - real["track"][f]["lag_ms"]) / 20.0
    return s


def main():
    config_path, out = sys.argv[1], sys.argv[2]
    planner = None if len(sys.argv) <= 3 else ("off" if sys.argv[3] == "off" else json.loads(sys.argv[3]))
    num = lambda i: float(sys.argv[i]) if len(sys.argv) > i and sys.argv[i] != "-" else None
    env, delay = make_env(config_path, planner, num(4), num(5), num(6))
    real_name = sys.argv[7] if len(sys.argv) > 7 else "capped"
    real = REAL_SETS[real_name]
    kv = num(8)
    if kv is not None:
        env.model.actuator_biasprm[env.actuator_ids, 2] *= kv
    duty = num(9)  # the servo's torque-limit register caps its PWM duty, which scales both stall torque and no-load speed (robot_test runs at 500 of 1000)
    if duty is not None:
        env._stall *= duty
        env._cap *= duty
        env._curve_w0 *= duty
    free = real_name == "free"
    summary, per = run_all(env, delay, step10=free, track_joints=["r_hip_z"] if free else None)
    print(f"planner {getattr(env, '_planner_on', False)} accel {getattr(env, 'planner_accel', None)} delay {delay * 1000:.0f} ms lag tau {env.servo_lag_tau * 1000:.0f} ms "
          f"backlash {math.degrees(env.backlash_deadband):.2f} deg kp {float(env.model.actuator_gainprm[env.actuator_ids[0], 0]):.1f} kv x{kv or 1.0}")
    f0 = lambda x: "ND" if x is None else f"{x:.0f}"
    for name in ("step", "step10"):
        if name in summary and name in real:
            st, rs = summary[name], real[name]
            print(f"{name:7} sim dead {f0(st['dead_ms'])} t63 {f0(st['t63_ms'])} t90 {f0(st['t90_ms'])} ms, overshoot {f0(st['overshoot_pct'])}% | real "
                  f"{rs['dead_ms']:.0f} {rs['t63_ms']:.0f} {rs['t90_ms']:.0f}")
    for f in real["track"]:
        s, r = summary["track"][f], real["track"][f]
        print(f"sine {float(f):.0f} Hz  sim gain {s['gain']:.2f} lag {s['lag_ms']:.0f} ms | real {r['gain']:.2f} {r['lag_ms']:.0f}")
    print(f"mismatch {mismatch(summary, real):.2f}")
    Path(out).write_text(json.dumps({"config": config_path, "planner": planner, "delay_s": delay, "kv_scale": kv, "real_set": real_name, "summary": summary,
                                     "real": real, "mismatch": mismatch(summary, real), "joints": per}, indent=1))


if __name__ == "__main__":
    main()
