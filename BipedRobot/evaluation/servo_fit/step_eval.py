"""Large-signal check: the 6 Nov 2026 open-loop step tests (robot hanging, legs straight, one joint at a time, 5 and 10 deg, servo 'free' setting =
speed 3400 / accel 0 as the policies run, torque limit 500 = PWM duty 0.5, P32 D32 I0, read at 500 Hz) against the simulator.

Robot: hardware_tests/robot_results/robot_test_20261106_161443 (5 deg) and _161836 (10 deg), step.csv, mode 'free'. Each segment is normalised
(y - rest) / (target - rest); the median curve per joint type over both legs and the 8 segments is the reference.
Simulator: replay.lean_step on the right leg, all joints at 0 (legs straight), the tested joint stepped +amp, 0, -amp, 0 with 0.6 s dwell, angles
recorded at every 5 ms physics substep, duty 0.5. A ZOH delay (model change) is applied at 5 ms resolution; with interpolated delay the target
reaches the servo at the next control step.
"""
from __future__ import annotations

import collections
import csv
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import replay as R  # noqa: E402
import sim_eval as S  # noqa: E402

H = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "robot_runner", "robot_results") + "/"
RUNS = {5: "robot_test_20261106_161443", 10: "robot_test_20261106_161836"}
HW2T = {"hip_yaw": "hip_yaw", "hip_pitch_joint": "hip_pitch", "hip_roll_joint": "hip_roll", "knee_joint": "knee", "ankle_pitch_joint": "ankle_pitch",
        "ankle_roll_joint": "ankle_roll"}
TGRID = np.arange(0.0, 0.40, 0.005)
JT = ["hip_yaw", "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll"]


def robot_curves():
    out = {}
    for amp, run in RUNS.items():
        D = collections.defaultdict(list)
        for r in csv.DictReader(open(H + run + "/step.csv")):
            if r["mode"] != "free":
                continue
            D[(r["joint"], int(r["segment"]))].append((float(r["t_s"]), float(r["pos_steps"]), float(r["target_steps"])))
        per = collections.defaultdict(list)
        for (j, s), rows in sorted(D.items()):
            a = np.array(rows)
            prev = D.get((j, s - 1))
            y0 = np.mean(np.array(prev)[-60:, 1]) if prev else a[0, 1]
            span = a[0, 2] - y0
            if abs(span) < 0.5 * amp / 360 * 4096:
                continue
            tname = HW2T[j[2:]]
            per[tname].append(np.interp(TGRID, a[:, 0], (a[:, 1] - y0) / span))
        for t, curves in per.items():
            C = np.array(curves)
            out[(amp, t)] = (np.median(C, 0), np.percentile(C, 25, 0), np.percentile(C, 75, 0), len(C))
    return out


def times(y):
    def first(level):
        i = np.argmax(y >= level)
        return float(TGRID[i] * 1000) if y[i] >= level else float("nan")
    return first(0.05), first(0.63), first(0.9)


def sim_curves(setting, amps=(5, 10), duty=0.5):
    env = S.build(setting)
    zoh = setting.get("zoh", False)
    out = {}
    for amp in amps:
        a = np.radians(amp)
        for ti, t in enumerate(JT):
            q0 = np.zeros(12)  # legs straight; the tested joint at a centre with room for +-amp, as robot_test.enter_centre does
            q0[ti] = float(np.clip(0.0, env.jnt_min[ti] + a + 0.035, env.jnt_max[ti] - a - 0.035))
            T0 = q0.copy()
            R.hang_reset(env, q0, T0, setting.get("delay_s", 0.0) if zoh else setting.get("step_delay_s", 0.0), duty)
            A0 = R.target_to_action(env, T0)
            for _ in range(25):
                R.lean_step(env, A0, zoh_delay=zoh)
            curves = []
            for off in (a, 0.0, -a, 0.0):
                T = T0.copy()
                T[ti] = q0[ti] + off
                A = R.target_to_action(env, T)
                rest = env.data.qpos[env.joint_qpos_adrs[ti]]
                sq = []
                for _ in range(30):
                    R.lean_step(env, A, zoh_delay=zoh, substep_q=sq)
                y = np.array([q[ti] for q in sq])
                tt = (np.arange(len(y)) + 1) * env.sim_dt
                span = q0[ti] + off - rest
                curves.append(np.interp(TGRID, np.concatenate([[0.0], tt]), np.concatenate([[0.0], (y - rest) / span])))
            out[(amp, t)] = np.median(np.array(curves), 0)
    env.close()
    return out


def compare(setting, rob=None, quiet=False, tag=""):
    rob = rob or robot_curves()
    sim = sim_curves(setting)
    res = {}
    for key, (med, q25, q75, n) in rob.items():
        s = sim[key]
        m = TGRID <= 0.3
        res[f"{key[0]}deg {key[1]}"] = {"rms": float(np.sqrt(np.mean((s[m] - med[m]) ** 2))), "robot_t": times(med), "sim_t": times(s), "n": n}
        if not quiet:
            print(f"{tag}{key[0]:2d} deg {key[1]:12s} rms {res[f'{key[0]}deg {key[1]}']['rms']:.3f} | 5/63/90% robot " + "/".join(f"{x:.0f}" for x in times(med))
                  + " sim " + "/".join(f"{x:.0f}" for x in times(s)) + " ms", flush=True)
    return res, sim, rob


if __name__ == "__main__":
    compare(dict(delay_s=0.0, duty=0.5), tag="current lag10 interp ")
