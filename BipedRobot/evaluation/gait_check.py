"""Gait check (27 Nov 2026, owner: "it should have a symmetric gait, the distance between the legs is really low, and why is it shaking a lot?").
One policy on LINE (robot: robot-like servo, aligned meshes, sensor offset, 20 ms; harsh: plus 40 ms and in-loop gear play 1.75 deg), 0.1 m/s, 10 walks
of 20 s (seeds 9800-9809), at u 1 and u 0. Reports, over steps 100 on of upright walks:
  symmetry: left and right stride length (foot x between its own touchdowns), stance time, swing time, and the symmetry index 2|L-R|/(L+R) in %;
  leg spacing: lateral foot gap (env.stance_width_now) and knee gap (lateral distance of the two lower-leg bodies in the torso's heading frame), mm;
  shake: 5-25 Hz rms of commanded and measured angles per joint (deg), and the frequency of the largest measured-shake peak.
Usage: gait_check.py ARM SEED LINE  -> prints, and gaitcheck/<arm>_s<seed>_<line>.json"""
import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import mujoco
import numpy as np
import torch
torch.set_num_threads(1)
V = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V)
import heading_integral_eval as hi  # noqa: E402
rs = hi.rs
NAMES = ["r_hip_z", "r_hip_y", "r_hip_x", "r_knee", "r_ankle_x", "r_ankle_y", "l_hip_z", "l_hip_y", "l_hip_x", "l_knee", "l_ankle_x", "l_ankle_y"]
STEPS = 1000


def band(x, lo=5, hi_=25):
    X = np.fft.rfft(x - x.mean(axis=0), axis=0); f = np.fft.rfftfreq(len(x), 0.02); m = (f >= lo) & (f <= hi_)
    return np.sqrt((np.abs(X[m]) ** 2).sum(axis=0) * 2) / len(x), f, np.abs(X)


def walk(policy, arm, seed, line, u, s):
    env = hi.make_line(arm, seed, STEPS, line)
    o, _ = env.reset(seed=s, options={"desired_goal": np.array([rs.CMD, 0, 0, u, u, u], np.float32)})
    env._bias = {"joint_pos": np.zeros(env.num_joints, np.float32), "gyro": np.zeros(3, np.float32), "gravity": rs.G_BIAS.copy()}
    m = env.model; bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    feet, knees = (bid("r_foot"), bid("l_foot")), (bid("r_lower_leg"), bid("l_lower_leg"))
    T, Q, gap, kgap, cont, footx, fell = [], [], [], [], [], [], False
    for k in range(STEPS):
        o, _, term, trunc, info = env.step(np.asarray(policy(o), np.float32))
        if term:
            fell = True; break
        if k < 100:
            continue
        R = env.data.xmat[env.torso_body_id].reshape(3, 3); yaw = np.arctan2(R[1, 0], R[0, 0]); left = np.array([-np.sin(yaw), np.cos(yaw)])
        T.append(env.data.ctrl[env.actuator_ids].copy()); Q.append(np.array([env.data.qpos[a] for a in env.joint_qpos_adrs]))
        gap.append(env.stance_width_now()); kgap.append(abs(float(np.dot(env.data.xpos[knees[1]][:2] - env.data.xpos[knees[0]][:2], left))))
        cont.append(env._feet_contact().copy()); fwd = np.array([np.cos(yaw), np.sin(yaw)])
        footx.append([float(np.dot(env.data.xpos[f][:2], fwd)) for f in feet])
    env.close()
    if fell or len(cont) < 200:
        return None
    C, FX = np.array(cont), np.array(footx); out = {}
    for side, i in (("right", 0), ("left", 1)):
        td = np.where((C[1:, i] > 0.5) & (C[:-1, i] < 0.5))[0] + 1; lo = np.where((C[1:, i] < 0.5) & (C[:-1, i] > 0.5))[0] + 1
        stride = np.diff(FX[td, i]) if len(td) > 1 else np.array([])
        swing = [(t - l) * 0.02 for l in lo for t in td[td > l][:1]]; stance = [(l - t) * 0.02 for t in td for l in lo[lo > t][:1]]
        out[side] = dict(stride_m=float(np.median(stride)) if len(stride) else None, swing_s=float(np.median(swing)) if swing else None,
                         stance_s=float(np.median(stance)) if stance else None, steps=int(len(td)))
    sc, f, _ = band(np.degrees(np.array(T))); sq, f, spec = band(np.degrees(np.array(Q)))
    m_ = (f >= 5) & (f <= 25); peak = float(f[m_][np.argmax(spec[m_].mean(axis=1))])
    return dict(sides=out, foot_gap_mm=float(np.mean(gap) * 1000), foot_gap_p1_mm=float(np.percentile(gap, 1) * 1000),
                knee_gap_mm=float(np.mean(kgap) * 1000), knee_gap_min_mm=float(np.min(kgap) * 1000),
                cmd_shake=sc.tolist(), meas_shake=sq.tolist(), meas_peak_hz=peak)


def si(a, b):
    return None if a is None or b is None or (a + b) == 0 else 200 * abs(a - b) / (a + b)


arm, seed, line = sys.argv[1], int(sys.argv[2]), sys.argv[3]
policy, _ = rs.load_policy(f"{rs.R}/checkpoints/fast_{rs.run_name(arm)}_20261102_seed{seed}/seed_{seed}/sb3_her_final.pt")
res = {}
for u in (1.0, 0.0):
    W = [w for w in (walk(policy, arm, seed, line, u, s) for s in range(9800, 9810)) if w]
    if not W:
        print(f"{arm} s{seed} {line} u {u:g}: no walk stayed up"); continue
    med = lambda f: float(np.median([f(w) for w in W if f(w) is not None])) if any(f(w) is not None for w in W) else None
    r = {k: med(lambda w, s=s, k=k: w["sides"][s][k]) for s in ("right", "left") for k in ("stride_m", "swing_s", "stance_s")} if False else None
    S = {s: {k: med(lambda w, s=s, k=k: w["sides"][s][k]) for k in ("stride_m", "swing_s", "stance_s")} for s in ("right", "left")}
    cs, ms = np.mean([w["cmd_shake"] for w in W], axis=0), np.mean([w["meas_shake"] for w in W], axis=0)
    res[f"u{u:g}"] = dict(walks_up=len(W), sides=S, si_stride=si(S["right"]["stride_m"], S["left"]["stride_m"]), si_stance=si(S["right"]["stance_s"], S["left"]["stance_s"]),
                          si_swing=si(S["right"]["swing_s"], S["left"]["swing_s"]), foot_gap_mm=med(lambda w: w["foot_gap_mm"]), foot_gap_p1_mm=med(lambda w: w["foot_gap_p1_mm"]),
                          knee_gap_mm=med(lambda w: w["knee_gap_mm"]), knee_gap_min_mm=float(min(w["knee_gap_min_mm"] for w in W)),
                          cmd_shake=dict(zip(NAMES, np.round(cs, 2).tolist())), meas_shake=dict(zip(NAMES, np.round(ms, 2).tolist())),
                          cmd_shake_mean=float(cs.mean()), meas_shake_mean=float(ms.mean()), meas_peak_hz=med(lambda w: w["meas_peak_hz"]))
    x = res[f"u{u:g}"]; f = lambda v, d=1: "-" if v is None else f"{v:.{d}f}"
    print(f"{arm} s{seed} {line} u {u:g}: {len(W)}/10 up | stride R/L {f(S['right']['stride_m'], 3)}/{f(S['left']['stride_m'], 3)} m (SI {f(x['si_stride'])}%), "
          f"stance R/L {f(S['right']['stance_s'], 2)}/{f(S['left']['stance_s'], 2)} s (SI {f(x['si_stance'])}%), swing R/L {f(S['right']['swing_s'], 2)}/{f(S['left']['swing_s'], 2)} s (SI {f(x['si_swing'])}%) | "
          f"foot gap {f(x['foot_gap_mm'], 0)} mm (p1 {f(x['foot_gap_p1_mm'], 0)}), knee gap {f(x['knee_gap_mm'], 0)} mm (min {f(x['knee_gap_min_mm'], 0)}) | "
          f"shake cmd {x['cmd_shake_mean']:.2f} meas {x['meas_shake_mean']:.2f} deg, peak {f(x['meas_peak_hz'])} Hz; top joints {sorted(x['meas_shake'].items(), key=lambda kv: -kv[1])[:3]}", flush=True)
os.makedirs(f"{V}/gaitcheck", exist_ok=True); json.dump(res, open(f"{V}/gaitcheck/{arm}_s{seed}_{line}.json", "w"))
