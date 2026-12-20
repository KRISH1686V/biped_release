"""Step 3: fit simulator servo parameters to the robot (CPU, Nelder-Mead in transformed coordinates).

Objective = sim_eval.score on the FIT runs (small-signal FRF of hanging runs at action scale 0.3: log gain ratio^2 + (phase difference / 30 deg)^2 per
3-Hz band, 1-15 Hz, 15-20 Hz at weight 0.3, median over run x leg per joint type) + 0.1 (step rms / 0.1)^2 (6 Nov 5 and 10 deg steps, normalised
curves 0-300 ms, mean over joint types): the large steps must stay matched while the small-signal response is fitted.

Models (argument 1):
  rigid_zoh    lag filter off, delay as a pure ZOH shift (MODEL CHANGE), kp scale, kv, joint armature, friction loss, command deadband
  rigid_interp the same with the code's interpolated delay (existing code; kp, kv, armature and friction loss are XML values, see report)
  rigid_cfg    existing config knobs only, rigid servo: lag off, command deadband, interpolated delay, kp scale (motor strength); XML kv, armature, friction
  play_cfg     existing config knobs only: validity.servo_play (play, stiffness, damping, motor_inertia, link_armature), motor strength (kp scale,
               torque limit scaled with it), lag tau, interpolated delay
Split (argument 2): 'policy' = fit on r11v_s14 runs, hold out r11ve_s12 and r14p_s12; 'time' = fit on even, hold out odd runs (chronological).
Output ../data/fit_<model>_<split>.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import sflib as L  # noqa: E402
import sim_eval as S  # noqa: E402
import step_eval as E  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data") + "/"

MODELS = {
    # name: (parameter names, x0, lower, upper, builder)
    "rigid_zoh": (["kp_scale", "kv", "armature", "frictionloss", "delay_ms", "deadband_deg"],
                  [2.0, 1.5, 0.015, 0.10, 12.0, 0.2], [0.5, 0.2, 0.002, 0.005, 0.0, 0.0], [8.0, 8.0, 0.05, 0.4, 40.0, 0.8]),
    "rigid_interp": (["kp_scale", "kv", "armature", "frictionloss", "delay_ms", "deadband_deg"],
                     [2.0, 1.5, 0.015, 0.10, 5.0, 0.2], [0.5, 0.2, 0.002, 0.005, 0.0, 0.0], [8.0, 8.0, 0.05, 0.4, 40.0, 0.8]),
    "rigid_cfg": (["kp_scale", "delay_ms", "deadband_deg"], [2.0, 20.0, 0.4], [0.5, 0.0, 0.0], [8.0, 40.0, 0.8]),
    "play_cfg": (["kp_scale", "play_deg", "stiffness", "damping", "motor_inertia", "link_armature", "lag_ms", "delay_ms"],
                 [1.5, 0.3, 150.0, 1.0, 0.015, 0.005, 0.0, 5.0], [0.5, 0.0, 10.0, 0.0, 0.002, 0.0005, 0.0, 0.0], [6.0, 3.0, 600.0, 6.0, 0.05, 0.03, 20.0, 40.0]),
}
LOGP = {"kp_scale", "kv", "armature", "frictionloss", "stiffness", "motor_inertia", "link_armature"}


def setting_for(model, p):
    p = dict(p)
    if model == "rigid_cfg":  # existing config knobs only: lag off, command deadband, interpolated delay, kp via motor strength; XML kv, armature, friction
        return dict(actuator={"enable_lag": False, "backlash_deadband": float(np.radians(p["deadband_deg"])), "enable_backlash": p["deadband_deg"] > 0},
                    servo=dict(kp_scale=p["kp_scale"]), delay_s=p["delay_ms"] / 1000.0, zoh=False, duty="run")
    if model.startswith("rigid"):
        return dict(actuator={"enable_lag": False, "backlash_deadband": float(np.radians(p["deadband_deg"])), "enable_backlash": p["deadband_deg"] > 0},
                    servo=dict(kp_scale=p["kp_scale"], kv=p["kv"], armature=p["armature"], frictionloss=p["frictionloss"]),
                    delay_s=p["delay_ms"] / 1000.0, zoh=model == "rigid_zoh", duty="run")
    if model == "play_cfg":
        return dict(actuator={"servo_lag_tau": p["lag_ms"] / 1000.0, "enable_lag": p["lag_ms"] > 0.05},
                    validity={"servo_play": {"deg": [p["play_deg"], p["play_deg"]], "stiffness": p["stiffness"], "damping": p["damping"],
                                             "motor_inertia": p["motor_inertia"], "link_armature": p["link_armature"]}},
                    play=True, servo=dict(kp_scale=p["kp_scale"], torque_scale=p["kp_scale"]), delay_s=p["delay_ms"] / 1000.0, zoh=False, duty="run",
                    torque_coupled=True)
    raise ValueError(model)


def split_runs(runs, split):
    small = [r for r in runs if r["scale"] <= 0.31]
    if split == "policy":
        fit = [r for r in small if "r11v_s14" in r["policy"]]
        hold = [r for r in small if "r11v_s14" not in r["policy"]]
    else:
        fit, hold = small[0::2], small[1::2]
    large = [r for r in runs if r["scale"] >= 0.99]
    return fit, hold, large


def to_x(model, p):
    names = MODELS[model][0]
    return np.array([np.log(p[n]) if n in LOGP else p[n] for n in names])


def from_x(model, x):
    names, _, lo, hi = MODELS[model]
    p = {}
    for n, v, a, b in zip(names, x, lo, hi):
        v = float(np.exp(v)) if n in LOGP else float(v)
        p[n] = float(np.clip(v, a, b))
    return p


def objective(model, p, fit_runs, rob_steps, detail=False):
    st = setting_for(model, p)
    if st.pop("torque_coupled", False):
        # motor strength scales kp AND the torque limits (ValidLocoEnv motor_torque); servo_curve is unchanged, so torque_scale = kp_scale
        pass
    summ = S.summarize(S.evaluate(st, fit_runs), quiet=True)
    frf = S.score(summ)
    sres, _, _ = E.compare(st | {"step_delay_s": 0.0}, rob_steps, quiet=True)
    srms = float(np.mean([v["rms"] for v in sres.values()]))
    total = frf + 0.1 * (srms / 0.1) ** 2
    if detail:
        return total, frf, srms, summ, sres
    return total


def main():
    model, split = sys.argv[1], sys.argv[2]
    budget_s = float(sys.argv[3]) if len(sys.argv) > 3 else 780.0
    runs = L.load_runs(min_rows=300, stages=("hang",))
    fit_runs, hold_runs, large_runs = split_runs(runs, split)
    fit_sub = fit_runs[::2] if len(fit_runs) > 8 else fit_runs  # search on every other fit run; the full fit set is scored at the end
    rob_steps = E.robot_curves()
    names, x0, lo, hi = MODELS[model]
    t0 = time.time()
    hist = []

    def f(x):
        if time.time() - t0 > budget_s:
            return 1e9
        p = from_x(model, x)
        v = objective(model, p, fit_sub, rob_steps)
        hist.append((v, p))
        if len(hist) % 10 == 0:
            b = min(hist, key=lambda h: h[0])
            print(f"[{time.time() - t0:5.0f}s] eval {len(hist)} best {b[0]:.4f} " + " ".join(f"{k} {v:.4g}" for k, v in b[1].items()), flush=True)
        return v
    x = to_x(model, dict(zip(names, x0)))
    step = np.array([0.4 if n in LOGP else (5.0 if n.endswith("_ms") else 0.15) for n in names])
    sim0 = np.vstack([x] + [x + np.eye(len(x))[i] * step[i] for i in range(len(x))])
    minimize(f, x, method="Nelder-Mead", options={"initial_simplex": sim0, "maxfev": 400, "xatol": 1e-3, "fatol": 1e-4})
    best = min(hist, key=lambda h: h[0])[1]
    out = {"model": model, "split": split, "best": best, "n_evals": len(hist), "seconds": time.time() - t0,
           "fit_runs": [r["name"] for r in fit_runs], "hold_runs": [r["name"] for r in hold_runs]}
    for tag, R_ in (("fit", fit_runs), ("hold", hold_runs), ("large", large_runs)):
        tot, frf, srms, summ, sres = objective(model, best, R_, rob_steps, detail=True)
        out[tag] = {"total": tot, "frf_score": frf, "step_rms": srms, "summary": summ}
        print(f"{tag:5s} total {tot:.3f} frf {frf:.3f} step rms {srms:.3f}")
        S.summarize(S.evaluate(setting_for(model, best), R_), tag=f"  {tag} ")
    out["steps"] = sres
    json.dump(out, open(OUT + f"fit_{model}_{split}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
