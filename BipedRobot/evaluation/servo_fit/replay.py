"""Replays the robot's logged joint targets into the training simulator, robot hanging (fixed base), CPU only.

The env is the training env class (ValidLocoEnv, fast/valid_env.py) built from a training config at realism 'full' (delay, lag, command deadband
on), domain randomisation and pushes off so every setting is explicit. The base is held by giving its six DoFs an armature of 1e6 (as in
hardware_tests/sim_servo.py), so gravity still loads the dangling legs.

lean_step() repeats HERLocoEnv.step's actuator chain (her_loco_env.py lines 456-498: delay buffer with linear interpolation, action -> target, first
order lag filter, command deadband, motor strength, ctrl clip) and ValidLocoEnv.step's physics callbacks (servo_curve / servo_play), without the
observation and reward work. check_equal() confirms it reproduces env.step exactly.

Extra options that are NOT in the code (marked as model changes in the report):
  zoh_delay: the delay applied as a pure time shift of the held target at physics-substep resolution, instead of interpolating the action buffer.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))
from BipedRobot.fast.valid_env import ValidLocoEnv  # noqa: E402
from BipedRobot.train_her_biped import build_env_config  # noqa: E402

CFG = str(_Path(__file__).resolve().parents[2] / "config/v2_deploy_budget_alpha30_r17wS_fit.yaml")


def make_env(config_path=CFG, actuator=None, validity=None, drop_validity=()):
    config = yaml.safe_load(Path(config_path).read_text())
    if actuator:
        config["actuator"].update(actuator)
    v = config.setdefault("validity", {})
    for k in drop_validity:
        v.pop(k, None)
    if validity:
        v.update(validity)
    env_config = build_env_config(config, "full", False)
    env_config["validity"] = copy.deepcopy(config["validity"])
    env_config["push_enabled"] = False
    env_config["domain_randomization"]["enabled"] = False
    env_config["shaping"]["action_filter"] = False  # the logged robot target is already filtered
    env_config["validity"].pop("gait_ref", None)
    env = ValidLocoEnv(config=copy.deepcopy(env_config), render_mode=None)
    return env


def target_to_action(env, T):
    """Inverse of HERLocoEnv._action_to_target (piecewise linear about the home pose)."""
    d = env.default_qpos.astype(np.float64)
    pos = (env.jnt_max - env.default_qpos).astype(np.float64) * env.action_range_fraction
    neg = (env.default_qpos - env.jnt_min).astype(np.float64) * env.action_range_fraction
    e = np.asarray(T, np.float64) - d
    return np.clip(np.where(e >= 0, e / pos, e / neg), -1.0, 1.0).astype(np.float32)


def set_servo(env, kp_scale=None, kv=None, armature=None, frictionloss=None, torque_scale=None):
    """In-memory model changes for the fit (XML values otherwise). kp through ValidLocoEnv's own motor-torque path when torque_scale is None."""
    ids, dofs = env.actuator_ids, env.joint_dof_adrs
    if kp_scale is not None:
        env.model.actuator_gainprm[ids, 0] = env._kp0 * kp_scale
        env.model.actuator_biasprm[ids, 1] = env._kb0 * kp_scale
    if kv is not None:
        env.model.actuator_biasprm[ids, 2] = -kv
        env._kv0 = np.full(len(ids), float(kv))
    if armature is not None:
        env.model.dof_armature[dofs] = armature
        env._arm0 = np.full(len(dofs), float(armature))
    if frictionloss is not None:
        env.model.dof_frictionloss[dofs] = frictionloss
    if torque_scale is not None:
        env._torque_scale = np.full(len(ids), float(torque_scale))


def hang_reset(env, q0, T0, delay_s, duty=1.0, base_quat=(1.0, 0.0, 0.0, 0.0)):
    """Reset, hold the base 0.40 m up, joints at the robot's measured angles, the actuator chain primed with the first target."""
    keep = {k: getattr(env, k) for k in ("_kv0", "_arm0")}
    gain = env.model.actuator_gainprm[env.actuator_ids, 0].copy(), env.model.actuator_biasprm[env.actuator_ids, 1:3].copy()
    arm, fl = env.model.dof_armature[env.joint_dof_adrs].copy(), env.model.dof_frictionloss[env.joint_dof_adrs].copy()
    env.reset(seed=1)
    play = getattr(env, "_play_on", False)
    if not play:  # _play_reset put back the model's armature and kv: re-apply the fitted ones
        env.model.dof_armature[env.joint_dof_adrs] = arm
        env.model.actuator_biasprm[env.actuator_ids, 1:3] = gain[1]
    else:
        env.model.actuator_biasprm[env.actuator_ids, 1] = gain[1][:, 0]
    env.model.actuator_gainprm[env.actuator_ids, 0] = gain[0]
    env.model.dof_frictionloss[env.joint_dof_adrs] = fl
    for k, v in keep.items():
        setattr(env, k, v)
    env.model.dof_armature[:6] = 1e6
    env.data.qpos[:3] = (0.0, 0.0, 0.40)
    env.data.qpos[3:7] = base_quat
    env.data.qvel[:] = 0.0
    env.data.qpos[env.joint_qpos_adrs] = q0
    env._active_delay = float(delay_s)
    env._motor_strength_scale = np.ones(env.num_joints, dtype=np.float32)
    if env._curve_w0 is not None:
        env._duty = float(duty)
        env._stall, env._cap, env._curve_w0 = env._stall0 * duty, env._cap0 * duty, env._curve_w00 * duty
    a0 = target_to_action(env, T0)
    env._action_buffer.clear()
    for i in range(10):
        env._action_buffer.append((-(10 - i) * env.dt, a0.copy()))
    env._filtered_action = np.asarray(T0, np.float32).copy()
    env._backlash_state = np.asarray(T0, np.float32).copy()
    env._delayed_action = np.asarray(T0, np.float32).copy()
    env._step_count = 0
    env.data.ctrl[env.actuator_ids] = T0
    if play:
        env._play_m = np.asarray(q0, np.float64).copy()
        env._play_w = np.zeros(env.num_joints)
        env._play_target = np.asarray(T0, np.float64).copy()
    mujoco.mj_forward(env.model, env.data)
    env._zoh_prev = np.asarray(T0, np.float64).copy()
    env._zq = []


def lean_step(env, action, zoh_delay=False, substep_q=None):
    """One 20 ms control step of the training env's actuator chain and physics (no observation or reward)."""
    action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
    curr_time = env._step_count * env.dt
    env._action_buffer.append((curr_time, action.copy()))
    if env.enable_delay and not zoh_delay:
        delayed = env._retrieve_delayed_action(curr_time, env._active_delay)
    else:
        delayed = action.copy()
    target = env._action_to_target(delayed)
    if env.enable_lag:
        alpha = env.dt / (env.servo_lag_tau + env.dt)
        env._filtered_action = env._filtered_action + alpha * (target - env._filtered_action)
    else:
        env._filtered_action = target.copy()
    if env.enable_backlash:
        delta = env._filtered_action - env._backlash_state
        mask = np.abs(delta) > env.backlash_deadband
        env._backlash_state[mask] = env._backlash_state[mask] + np.sign(delta[mask]) * (np.abs(delta[mask]) - env.backlash_deadband)
        cmd = env._backlash_state.copy()
    else:
        cmd = env._filtered_action.copy()
    applied = env.default_qpos + (cmd - env.default_qpos) * env._motor_strength_scale
    applied = np.clip(applied, env.ctrl_min, env.ctrl_max)
    play = getattr(env, "_play_on", False)
    env._plan_new = True
    env._play_new = True
    cb = env._servo_all if play else (env._servo_both if env._planner_on else (env._servo_curve if env._curve_w0 is not None else None))
    zoh = zoh_delay and env.enable_delay
    if zoh:  # the target written now reaches the servo nsw substeps later and is held until the next one does
        env._zq.append((env._step_count * env.frame_skip + int(np.ceil(env._active_delay / env.sim_dt - 1e-9)), np.asarray(applied, np.float64).copy()))
    if cb is not None:
        mujoco.set_mjcb_control(cb)
    try:
        for s in range(env.frame_skip):
            if zoh:
                k = env._step_count * env.frame_skip + s
                while env._zq and env._zq[0][0] <= k:
                    env._zoh_prev = env._zq.pop(0)[1]
                env.data.ctrl[env.actuator_ids] = env._zoh_prev
            else:
                env.data.ctrl[env.actuator_ids] = applied
            if play:
                env._play_new = True
            mujoco.mj_step(env.model, env.data)
            if substep_q is not None:
                substep_q.append(env.data.qpos[env.joint_qpos_adrs].copy())
    finally:
        mujoco.set_mjcb_control(None)
        if play and env._play_target is not None:
            lo, hi = env._play_limits(env._play_w)
            env.model.actuator_forcerange[env.actuator_ids, 0], env.model.actuator_forcerange[env.actuator_ids, 1] = lo, hi
            env.data.ctrl[env.actuator_ids] = env._play_target
    env._step_count += 1
    return env.data.qpos[env.joint_qpos_adrs].copy()


def replay(env, T, q0, delay_s, duty=1.0, zoh_delay=False):
    """Targets T (N x 12, rad) written one per 20 ms step; returns the joint angles at the end of each step (N x 12): row k matches robot q_{k+1}."""
    hang_reset(env, q0, T[0], delay_s, duty)
    A = target_to_action(env, T)
    out = np.empty((len(T), env.num_joints))
    for k in range(len(T)):
        out[k] = lean_step(env, A[k], zoh_delay=zoh_delay)
    return out


def check_equal(n=200, seed=0):
    """lean_step against env.step on the same random targets: returns the largest joint-angle difference (rad)."""
    rng = np.random.default_rng(seed)
    res = {}
    for tag, val in (("curve", None), ("play", {"servo_play": {"deg": [1.5, 1.5]}})):
        env1, env2 = make_env(validity=val), make_env(validity=val)
        if val:
            env1._play_on = env2._play_on = True
            env1.enable_backlash = env2.enable_backlash = False
        T = env1.default_qpos + np.cumsum(rng.normal(0, 0.01, (n, 12)), axis=0)
        q0 = env1.default_qpos.astype(np.float64)
        for e in (env1, env2):
            hang_reset(e, q0, T[0], 0.013, 0.8)
        A = target_to_action(env1, T)
        d = 0.0
        for k in range(n):
            a = lean_step(env1, A[k])
            env2.step(A[k])
            d = max(d, float(np.abs(a - env2.data.qpos[env2.joint_qpos_adrs]).max()))
        res[tag] = d
    return res


if __name__ == "__main__":
    print(check_equal())
