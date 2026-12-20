"""Evaluate all robot_real_v2 exported .npz policies on clean, slick (mu=0.14), matte (mu=0.50),
and harsh ValidEnv (servo_play + delay + duty) lines, export _replay.npz files, and select BEST_walker_main_real.npz."""
import glob, json, math, os, shutil, sys
from pathlib import Path
import numpy as np
import mujoco

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"

DST = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[1] / "BipedRobot"
XML = str(ROOT / "envs/assets/robotV2/robot_v2_train.xml")
JNAMES = ["r_hip_z","r_hip_x","r_hip_y","r_knee","r_ankle_y","r_ankle_x",
          "l_hip_z","l_hip_x","l_hip_y","l_knee","l_ankle_y","l_ankle_x"]

sys.path.insert(0, str(DST))
sys.path.insert(0, str(ROOT.parent))
from run_policy import PolicyCore, gravity_in_body, robot_yaw  # noqa: E402
from BipedRobot.evaluation_suite_v2 import load_env_config  # noqa: E402
from BipedRobot.fast.collector import env_class  # noqa: E402


def band_rms(x, lo=5.0, hi=25.0, hz=50.0):
    x = np.asarray(x, float)
    X = np.fft.rfft(x - x.mean(axis=0), axis=0)
    f = np.fft.rfftfreq(len(x), 1.0 / hz)
    m = (f >= lo) & (f <= hi)
    return np.sqrt((np.abs(X[m]) ** 2).sum(axis=0) * 2) / len(x)


def export_replay_for(npz_path, out_rep, u_val=0.5, cmd_spd=0.1, seconds=10.0):
    mj = mujoco.MjModel.from_xml_path(XML)
    d = mujoco.MjData(mj)
    mujoco.mj_resetData(mj, d)
    core = PolicyCore(str(npz_path))
    q_idxs = [mj.jnt_qposadr[mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JNAMES]
    v_idxs = [mj.jnt_dofadr[mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JNAMES]
    a_idxs = [mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JNAMES]
    for i, qi in enumerate(q_idxs):
        d.qpos[qi] = core.default[i]
    d.qpos[2] = 0.455
    mujoco.mj_forward(mj, d)
    core.reset()
    u = np.array([u_val] * 3, np.float32)
    cmd = np.array([cmd_spd, 0.0, 0.0], np.float32)
    sub = int(round(0.02 / mj.opt.timestep))
    imu_prev, imu_h = None, 0.0
    targets, q_sim = [], []
    for k in range(int(seconds * 50)):
        q = d.qpos[q_idxs].astype(np.float32)
        qd = d.qvel[v_idxs].astype(np.float32)
        q_s = d.qpos[3:7].copy()
        grav = np.array(gravity_in_body(q_s), np.float32)
        gyro = d.qvel[3:6].astype(np.float32)
        yn = robot_yaw(q_s, np.eye(3))
        if imu_prev is not None:
            imu_h += math.remainder(yn - imu_prev, 2 * math.pi)
        imu_prev = yn
        core.heading_external = imu_h
        _, tgt = core.step(q, qd, gyro, grav, cmd, u, 1.0 * min(1.0, k * 0.02 / 2.0))
        targets.append(tgt.copy())
        q_sim.append(d.qpos[q_idxs].copy())
        for ai, tv in zip(a_idxs, tgt):
            d.ctrl[ai] = tv
        for _ in range(sub):
            mujoco.mj_step(mj, d)
    z = np.load(npz_path, allow_pickle=False)
    np.savez(out_rep, target=np.array(targets, np.float32), q_sim=np.array(q_sim, np.float32),
             dt=np.float64(0.02), servo_names=z["servo_names"], command=np.float64(cmd_spd), checkpoint=str(npz_path))


def mj_walk(npz_path, u0=0.0, u1=None, sw_s=15.0, seconds=30.0, mu=1.0, roll_err=0.0, delay_steps=0, off_deg=0.0, scale=0.9):
    mj = mujoco.MjModel.from_xml_path(XML)
    if mu < 1.0:
        mj.geom_friction[:, 0] = mu
    core = PolicyCore(str(npz_path))
    core.heading_offset = math.radians(off_deg)
    d = mujoco.MjData(mj)
    mujoco.mj_resetData(mj, d)
    err = np.radians([0, 0, 0, 0, 0, roll_err, 0, 0, 0, 0, 0, -roll_err])
    q_idxs = [mj.jnt_qposadr[mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JNAMES]
    v_idxs = [mj.jnt_dofadr[mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JNAMES]
    a_idxs = [mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JNAMES]
    rf_id = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
    lf_id = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
    for i, qi in enumerate(q_idxs):
        d.qpos[qi] = core.default[i] + err[i]
    d.qpos[2] = 0.455
    mujoco.mj_forward(mj, d)
    core.reset()
    u = np.array([u0] * 3, np.float32)
    cmd = np.array([0.1, 0.0, 0.0], np.float32)
    sub = int(round(0.02 / mj.opt.timestep))
    imu_prev, imu_h = None, 0.0
    ctrl_buf = [core.default.copy() for _ in range(delay_steps + 1)]
    rzs, lzs, qs, tgts = [], [], [], []
    sw_k = int(round(sw_s * 50))
    for k in range(int(seconds * 50)):
        if u1 is not None and k == sw_k:
            u = np.array([u1] * 3, np.float32)
        q = (d.qpos[q_idxs] - err).astype(np.float32)
        qd = d.qvel[v_idxs].astype(np.float32)
        q_s = d.qpos[3:7].copy()
        grav = np.array(gravity_in_body(q_s), np.float32)
        gyro = d.qvel[3:6].astype(np.float32)
        yn = robot_yaw(q_s, np.eye(3))
        if imu_prev is not None:
            imu_h += math.remainder(yn - imu_prev, 2 * math.pi)
        imu_prev = yn
        core.heading_external = imu_h
        _, tgt = core.step(q, qd, gyro, grav, cmd, u, scale * min(1.0, k * 0.02 / 2.0))
        ctrl_buf.append(tgt.copy())
        for ai, tv, e in zip(a_idxs, ctrl_buf.pop(0), err):
            d.ctrl[ai] = tv + e
        for _ in range(sub):
            mujoco.mj_step(mj, d)
        if d.qpos[2] < 0.25:
            return dict(up=False, dur=k * 0.02)
        rzs.append(float(d.xpos[rf_id][2]))
        lzs.append(float(d.xpos[lf_id][2]))
        qs.append(np.degrees(q[[1, 3, 7, 9]]))
        tgts.append(np.degrees(tgt[[1, 3, 7, 9]]))
    wb, xb, yb, zb = d.qpos[3:7]
    yaw = math.degrees(math.atan2(2 * (wb * zb + xb * yb), 1 - 2 * (yb * yb + zb * zb)))
    fz_r, fz_l = float(np.ptp(rzs[100:]) * 1000), float(np.ptp(lzs[100:]) * 1000)
    sym = min(fz_r, fz_l) / max(1e-6, max(fz_r, fz_l))
    res = dict(up=True, dur=seconds, x=float(d.qpos[0]), y=float(d.qpos[1]), yaw=yaw, fz_r=fz_r, fz_l=fz_l, sym=sym)
    if u1 is not None:
        qs, tgts = np.array(qs), np.array(tgts)
        res["shk_b"] = float(band_rms(qs[sw_k - 250:sw_k]).mean())
        res["shk_a"] = float(band_rms(qs[sw_k + 50:sw_k + 300]).mean())
        res["cmd_b"] = float(band_rms(tgts[sw_k - 250:sw_k]).mean())
        res["cmd_a"] = float(band_rms(tgts[sw_k + 50:sw_k + 300]).mean())
    return res


def validenv_harsh_walk(npz_path, cfg_path, friction=0.18, seed=9850, u_val=0.0, off_deg=0.0):
    ecfg = load_env_config(str(cfg_path))
    ecfg["realism"], ecfg["push_enabled"], ecfg["max_episode_steps"] = "full", False, 1000
    ecfg["domain_randomization"]["friction_range"] = [friction, friction]
    ecfg["validity"]["use_friction_focus"] = False
    ecfg["shaping"]["reset_velocity"] = False
    env = env_class(ecfg)(config=ecfg, render_mode=None)
    env.reward_mode = "track"
    env.use_friction_focus = False
    o, _ = env.reset(seed=seed, options={"desired_goal": np.array([0.1, 0, 0, u_val, u_val, u_val], np.float32)})
    core = PolicyCore(str(npz_path))
    core.heading_offset = math.radians(off_deg)
    core.reset()
    q_idxs = env.joint_qpos_adrs
    v_idxs = env.joint_dof_adrs
    u = np.array([u_val] * 3, np.float32)
    cmd = np.array([0.1, 0.0, 0.0], np.float32)
    imu_prev, imu_h = None, 0.0
    rf_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
    lf_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
    rzs, lzs = [], []
    for k in range(1000):  # 20s
        q = env.data.qpos[q_idxs].astype(np.float32)
        qd = env.data.qvel[v_idxs].astype(np.float32)
        q_s = env.data.qpos[3:7].copy()
        grav = np.array(gravity_in_body(q_s), np.float32)
        gyro = env.data.qvel[3:6].astype(np.float32)
        yn = robot_yaw(q_s, np.eye(3))
        if imu_prev is not None:
            imu_h += math.remainder(yn - imu_prev, 2 * math.pi)
        imu_prev = yn
        core.heading_external = imu_h
        act, _ = core.step(q, qd, gyro, grav, cmd, u, 0.9 * min(1.0, k * 0.02 / 2.0))
        _, _, term, trunc, _ = env.step(act)
        rzs.append(float(env.data.xpos[rf_id][2]))
        lzs.append(float(env.data.xpos[lf_id][2]))
        if term:
            p = env.data.qpos[:2].copy()
            env.close()
            return dict(up=False, dur=(k + 1) * 0.02, y=float(p[1]))
        if trunc:
            break
    wb, xb, yb, zb = env.data.qpos[3:7]
    yaw = math.degrees(math.atan2(2 * (wb * zb + xb * yb), 1 - 2 * (yb * yb + zb * zb)))
    p = env.data.qpos[:2].copy()
    fz_r = float(np.ptp(rzs[100:]) * 1000) if len(rzs) > 100 else 0.0
    fz_l = float(np.ptp(lzs[100:]) * 1000) if len(lzs) > 100 else 0.0
    sym = min(fz_r, fz_l) / max(1e-6, max(fz_r, fz_l))
    env.close()
    return dict(up=True, dur=20.0, x=float(p[0]), y=float(p[1]), yaw=yaw, fz_r=fz_r, fz_l=fz_l, sym=sym)


def score_candidate(name, npz_path, cfg_path, off_deg=0.0):
    c_u0 = mj_walk(npz_path, u0=0.0, seconds=30.0, mu=1.0, off_deg=off_deg)
    c_10 = mj_walk(npz_path, u0=1.0, u1=0.0, sw_s=15.0, seconds=30.0, mu=1.0, off_deg=off_deg)
    c_01 = mj_walk(npz_path, u0=0.0, u1=1.0, sw_s=15.0, seconds=30.0, mu=1.0, off_deg=off_deg)
    # 4 slick tests + 4 matte tests (roll_err +2, -2, 0; + 1->0)
    slick = [
        mj_walk(npz_path, u0=0.0, seconds=20.0, mu=0.14, roll_err=re, delay_steps=2, off_deg=off_deg)
        for re in (0.0, +2.0, -2.0)
    ] + [mj_walk(npz_path, u0=1.0, u1=0.0, sw_s=10.0, seconds=25.0, mu=0.14, roll_err=+2.0, delay_steps=2, off_deg=off_deg)]
    matte = [
        mj_walk(npz_path, u0=0.0, seconds=20.0, mu=0.50, roll_err=re, delay_steps=2, off_deg=off_deg)
        for re in (0.0, +2.0, -2.0)
    ] + [mj_walk(npz_path, u0=1.0, u1=0.0, sw_s=10.0, seconds=25.0, mu=0.50, roll_err=+2.0, delay_steps=2, off_deg=off_deg)]

    # ValidEnv servo_play harsh tests (3 seeds slick 0.16 + 3 seeds matte 0.50)
    harsh = [validenv_harsh_walk(npz_path, cfg_path, mu, s, 0.0, off_deg) for mu in (0.16, 0.50) for s in (9850, 9851, 9852)]

    all_runs = [c_u0, c_10, c_01] + slick + matte + harsh
    up_cnt = sum(1 for r in all_runs if r["up"])
    up_tot = len(all_runs)
    dn_ok = c_10["up"] and c_10["shk_a"] < c_10["shk_b"]
    up_ok = c_01["up"] and c_01["shk_a"] > c_01["shk_b"]
    dn_ratio = (c_10["shk_a"] / c_10["shk_b"]) if c_10["up"] else 9.9
    up_ratio = (c_01["shk_a"] / c_01["shk_b"]) if c_01["up"] else 0.0
    side_med = float(np.median([abs(r["y"]) for r in ([c_u0] + slick + matte + harsh) if r["up"]])) if up_cnt else 9.9
    yaw_med = float(np.median([abs(r["yaw"]) for r in ([c_u0] + slick + matte + harsh) if r["up"]])) if up_cnt else 99.9
    sym_med = float(np.median([r["sym"] for r in ([c_u0] + slick + matte + harsh) if r["up"]])) if up_cnt else 0.0

    # Rank: maximize upright count, knob bidirectional success, symmetry & minimal sideways drift
    score = (up_cnt == up_tot) * 100 + up_cnt * 10 + (15 if (dn_ok and up_ok) else 0) + 5 * dn_ok + 5 * up_ok + 20 * sym_med - 30 * side_med - 1.0 * yaw_med
    return dict(
        name=name, npz=str(npz_path), up_cnt=up_cnt, up_tot=up_tot,
        dn_ok=dn_ok, up_ok=up_ok,
        shk_10=f"{c_10.get('shk_b',0):.3f}->{c_10.get('shk_a',0):.3f}" if c_10["up"] else "FELL",
        shk_01=f"{c_01.get('shk_b',0):.3f}->{c_01.get('shk_a',0):.3f}" if c_01["up"] else "FELL",
        side_med_m=side_med, yaw_med_deg=yaw_med, foot_sym=sym_med,
        c_u0_y=c_u0.get("y", 9.9) if c_u0["up"] else 9.9,
        c_u0_yaw=c_u0.get("yaw", 99.9) if c_u0["up"] else 99.9,
        slick_up=sum(r["up"] for r in slick), matte_up=sum(r["up"] for r in matte), harsh_up=sum(r["up"] for r in harsh),
        score=score,
    )


def main():
    dry = "--dry" in sys.argv
    cfg_main = ROOT / "runs/fast_deploylong7mr18bGRcapsftA2W90_20261102_seed13/seed_13/resolved_config.yaml"
    items = [
        ("walker_main_orig_off0", DST / "policies/walker_main.npz", cfg_main, 0.0),
        ("walker_main_sym_off0", DST / "policies/walker_main_sym.npz", cfg_main, 0.0),
    ]
    if not dry:
        for p in sorted((DST / "policies").glob("*.npz")):
            if p.name.endswith("_replay.npz"):
                continue
            stem = p.stem
            cfg_p = DST / "config_real_ft.yaml"
            if "lift" in stem:
                cfg_p = DST / "config_real_ft_lift.yaml"
            # prefer resolved_config if available
            if "_s" in stem:
                rc = ROOT / "runs" / stem.rsplit("_s", 1)[0] / f"seed_{stem.rsplit('_s', 1)[1]}" / "resolved_config.yaml"
                if rc.exists():
                    cfg_p = rc
            items.append((stem, p, cfg_p, 0.0))

    rows = []
    for name, npz_p, cfg_p, off in items:
        if not npz_p.exists():
            continue
        r = score_candidate(name, npz_p, cfg_p, off)
        rows.append(r)
        print(f"{name:28s} | up={r['up_cnt']:2d}/{r['up_tot']} (slick {r['slick_up']}/4, matte {r['matte_up']}/4, play {r['harsh_up']}/6) "
              f"| 1->0:{r['shk_10']} 0->1:{r['shk_01']} | med|y|={r['side_med_m']:.3f}m med|yaw|={r['yaw_med_deg']:.1f}deg sym={r['foot_sym']:.2f} | score={r['score']:.1f}", flush=True)

    trained = [r for r in rows if "orig" not in r["name"] and "sym_off0" not in r["name"]]
    if not dry and trained:
        best = max(trained, key=lambda x: x["score"])
        best_npz = DST / "policies/BEST_walker_main_real.npz"
        best_rep = DST / "policies/BEST_walker_main_real_replay.npz"
        shutil.copy2(best["npz"], best_npz)
        export_replay_for(best_npz, best_rep)
        lines = [
            "# Overnight Real-Robot Fine-Tune Tournament Report\n",
            f"**Selected Winner:** `{best['name']}` -> copied to `BEST_walker_main_real.npz` (+ `BEST_walker_main_real_replay.npz`)\n",
            "| Candidate | Total Up | Slick (mu=0.14) | Matte (mu=0.50) | Gear-Play Plant | 1->0 Shake | 0->1 Shake | Med |y| (m) | Med |yaw| (deg) | FootZ Sym | Score |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in sorted(rows, key=lambda x: -x["score"]):
            lines.append(f"| {r['name']} | {r['up_cnt']}/{r['up_tot']} | {r['slick_up']}/4 | {r['matte_up']}/4 | {r['harsh_up']}/6 | {r['shk_10']} | {r['shk_01']} | {r['side_med_m']:.3f} | {r['yaw_med_deg']:.1f} | {r['foot_sym']:.2f} | {r['score']:.1f} |")
        lines += [
            "\n## Pi Copy & Run Command (Zero Offset First!)",
            "```bash",
            "# On workstation:",
            "scp -r robot_runner <pi-user>@<pi-host>:~/",
            "# On Pi:",
            "cd ~/robot_real_v2 && python3 run_policy.py BEST_walker_main_real.npz --stage ground --speed 0.1 --budget 1,1,1 --budget-switch 15:0,0,0 --seconds 45 --action-scale 0.9 --torque-limit 700 --heading-source imu --clear-accel-cap --servo-accel 0 --imu-mount x,y,z --biped-ws ~/biped_ws/src/biped_ws",
            "```",
        ]
        (DST / "BEST_SELECTION_REPORT.md").write_text("\n".join(lines) + "\n")
        (DST / "eval_results.json").write_text(json.dumps(rows, indent=1))
        print(f"\nWINNER: {best['name']} -> {best_npz}")


if __name__ == "__main__":
    main()
