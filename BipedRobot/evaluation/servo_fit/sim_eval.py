"""Replays the robot's hanging-run targets into the simulator with a given servo setting and measures the same response as on the robot.

For every hanging run and joint: ARX(6, 20) FRF (as robot_causal.py) of target_k -> angle after step k (sim) and target_k -> q_{k+1} (robot),
band gains and phases, and the trace error (sim minus robot, both high-passed at 0.5 Hz so steady droop offsets are left out; also the raw RMS).
Usage as a module: evaluate(setting, runs) -> dict. CLI: sim_eval.py NAME (one of SETTINGS) -> ../data/sim_<NAME>.json
"""
from __future__ import annotations

import copy
import json
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import sflib as L  # noqa: E402
import replay as R  # noqa: E402
from robot_causal import fit_arx, frf  # noqa: E402

SOS = butter(2, 0.5, "highpass", fs=L.FS, output="sos")
SOS_HI = butter(4, [5.0, 24.0], "bandpass", fs=L.FS, output="sos")
F = np.fft.rfftfreq(128, L.DT)
FB = [(1, 3), (3, 6), (6, 9), (9, 12), (12, 15), (15, 20)]


def run_duty(r, mode):
    """The servo's PWM duty cap on the robot run: torque_limit / 1000, optionally times battery volts / 12 (the 6 Nov fit was at about 12 V)."""
    if isinstance(mode, (int, float)):
        return float(mode)
    tl = float(r["torque"] or 1000) / 1000.0
    if mode == "run":
        return tl
    if mode == "run_volts":
        return tl * float(np.median(r["volts"])) / 12.0
    raise ValueError(mode)


def resp(u, y):
    """ARX FRF and H1 of y on u (both 1-D)."""
    uh, yh = sosfiltfilt(SOS, u), sosfiltfilt(SOS, y)
    G = frf(*fit_arx(uh, yh), F)
    f, a, b, c, ns = L.spectra(u, y)
    return G, c / np.maximum(a, 1e-20), np.abs(c) ** 2 / np.maximum(a * b, 1e-30)


def bands(G):
    g = np.abs(G)
    ph = np.unwrap(np.angle(G))
    return np.array([[L.band_mean(F, g, lo, hi) for lo, hi in FB], [np.degrees(L.band_mean(F, ph, lo, hi)) for lo, hi in FB]])


_ROBOT_CACHE = {}


def robot_bands(r):
    key = r["name"]
    if key not in _ROBOT_CACHE:
        out = np.zeros((12, 2, len(FB)))
        Gs = np.zeros((12, len(F)), complex)
        for j in range(12):
            u, y = L.pair(r["T"], r["Q"], j)
            G, H1, coh = resp(u, y)
            out[j] = bands(G)
            Gs[j] = G
        _ROBOT_CACHE[key] = (out, Gs)
    return _ROBOT_CACHE[key]


def build(setting):
    s = setting
    env = R.make_env(config_path=s.get("config", R.CFG), actuator=s.get("actuator"), validity=s.get("validity"), drop_validity=s.get("drop_validity", ()))
    if s.get("play"):
        env._play_on = True
        env.enable_backlash = False
    R.set_servo(env, **s.get("servo", {}))
    return env


def evaluate(setting, runs, keep_traces=False):
    """setting: dict(config, actuator (dict of actuator.* overrides), validity (dict), play (bool), servo (set_servo kwargs), delay_s, zoh (bool), duty)."""
    env = build(setting)
    res = {"setting": {k: v for k, v in setting.items()}, "runs": []}
    for r in runs:
        duty = run_duty(r, setting.get("duty", "run"))
        qs = R.replay(env, r["T"], r["Q"][0], setting.get("delay_s", 0.02), duty=duty, zoh_delay=setting.get("zoh", False))
        rb, rG = robot_bands(r)
        sb = np.zeros((12, 2, len(FB)))
        sG = np.zeros((12, len(F)), complex)
        err_hp, err_raw, err_band, rob_band, sim_band = [], [], [], [], []
        for j in range(12):
            u = r["T"][:-1, j]
            ys, yr = qs[:-1, j], r["Q"][1:, j]
            G, _, _ = resp(u, ys)
            sb[j] = bands(G)
            sG[j] = G
            e = ys - yr
            err_raw.append(np.sqrt(np.mean(e ** 2)))
            err_hp.append(np.sqrt(np.mean(sosfiltfilt(SOS, e) ** 2)))
            err_band.append(np.sqrt(np.mean(sosfiltfilt(SOS_HI, e) ** 2)))
            rob_band.append(np.sqrt(np.mean(sosfiltfilt(SOS_HI, yr) ** 2)))
            sim_band.append(np.sqrt(np.mean(sosfiltfilt(SOS_HI, ys) ** 2)))
        rr = {"name": r["name"], "scale": r["scale"], "duty": duty, "robot": rb.tolist(), "sim": sb.tolist(),
              "err_raw_deg": np.degrees(err_raw).tolist(), "err_hp_deg": np.degrees(err_hp).tolist(), "err_5_24Hz_deg": np.degrees(err_band).tolist(),
              "q_5_24Hz_robot_deg": np.degrees(rob_band).tolist(), "q_5_24Hz_sim_deg": np.degrees(sim_band).tolist()}
        if keep_traces:
            rr["q_sim"] = qs
            rr["G_sim"], rr["G_rob"] = sG, rG
        res["runs"].append(rr)
    env.close()
    return res


def summarize(res, runs_filter=None, quiet=False, tag=""):
    """Median over run x leg of sim/robot band-gain ratio and phase difference, per joint type; trace errors."""
    R_ = [r for r in res["runs"] if runs_filter is None or runs_filter(r)]
    out = {}
    for ti, t in enumerate(L.JTYPES):
        ratio, dph, gs, gr, e1, e2, e3 = [], [], [], [], [], [], []
        for r in R_:
            for j in (ti, ti + 6):
                rb, sb = np.array(r["robot"][j]), np.array(r["sim"][j])
                ratio.append(sb[0] / np.maximum(rb[0], 1e-6))
                dph.append(sb[1] - rb[1])
                gs.append(sb[0])
                gr.append(rb[0])
                e1.append(r["err_hp_deg"][j])
                e2.append(r["err_5_24Hz_deg"][j])
                e3.append(r["q_5_24Hz_sim_deg"][j] / max(r["q_5_24Hz_robot_deg"][j], 1e-6))
        out[t] = {"gain_sim": np.median(gs, 0).tolist(), "gain_robot": np.median(gr, 0).tolist(), "ratio_med": np.median(ratio, 0).tolist(),
                  "ratio_q25": np.percentile(ratio, 25, 0).tolist(), "ratio_q75": np.percentile(ratio, 75, 0).tolist(),
                  "dphase_med_deg": np.median(dph, 0).tolist(), "err_hp_deg": float(np.median(e1)), "err_5_24Hz_deg": float(np.median(e2)),
                  "shake_ratio_sim_over_robot": float(np.median(e3))}
        if not quiet:
            o = out[t]
            print(f"{tag}{t:12s} ratio " + " ".join(f"{x:.2f}" for x in o["ratio_med"]) + " | dphase " + " ".join(f"{x:+.0f}" for x in o["dphase_med_deg"])
                  + f" | err hp {o['err_hp_deg']:.2f} 5-24Hz {o['err_5_24Hz_deg']:.2f} deg | shake sim/robot {o['shake_ratio_sim_over_robot']:.2f}", flush=True)
    return out


def score(summ, w_phase=1.0 / 30.0, bands_used=(0, 1, 2, 3, 4), w_hi=0.3):
    """One number: mean over joint types and bands of log(gain ratio)^2 + (phase difference / 30 deg)^2; the 15-20 Hz band at weight w_hi."""
    s, n = 0.0, 0.0
    for t, o in summ.items():
        for b in list(bands_used) + [5]:
            w = 1.0 if b in bands_used else w_hi
            s += w * (np.log(max(o["ratio_med"][b], 1e-3)) ** 2 + (o["dphase_med_deg"][b] * w_phase) ** 2)
            n += w
    return s / n


SETTINGS = {
    # current training servo (r17wS = r16m minus duty): delay drawn 0-40 ms in training; three fixed points here; duty 1.0 as trained
    "cur_d0": dict(delay_s=0.0, duty=1.0),
    "cur_d20": dict(delay_s=0.02, duty=1.0),
    "cur_d40": dict(delay_s=0.04, duty=1.0),
    # the same at the robot run's own torque limit (duty = torque_limit / 1000)
    "cur_d20_runduty": dict(delay_s=0.02, duty="run"),
    # round 14's in-loop gear play (r14p), 2 deg, 20 ms
    "play_r14p_d20": dict(delay_s=0.02, duty=1.0, play=True, validity={"servo_play": {"deg": [2.0, 2.0], "stiffness": 80.0, "damping": 1.0, "motor_inertia": 0.0234, "link_armature": 0.005}}),
}


if __name__ == "__main__":
    name = sys.argv[1]
    runs = L.load_runs(min_rows=300, stages=("hang",))
    res = evaluate(SETTINGS[name], runs)
    summ = summarize(res, tag=f"{name} all ")
    summ03 = summarize(res, lambda r: r["scale"] <= 0.31, tag=f"{name} s0.3 ")
    summ10 = summarize(res, lambda r: r["scale"] >= 0.99, tag=f"{name} s1.0 ")
    json.dump({"setting": SETTINGS[name], "summary_all": summ, "summary_s0.3": summ03, "summary_s1.0": summ10, "score_s0.3": score(summ03), "runs": res["runs"]},
              open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", f"sim_{name}.json"), "w"))
    print("score s0.3", score(summ03), "score s1.0", score(summ10))
