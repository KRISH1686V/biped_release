"""How each fitted servo parameter moves the simulated response, to size the training ranges (CPU).
One parameter at a time around the consensus (data/consensus_zoh.json), 10 hanging 30% runs (every other one), duty = the run's (0.5) unless named.
Prints the simulator / robot gain ratio per band, median over joints and run x leg. Output ../data/sensitivity.json"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import sflib as L  # noqa: E402
import sim_eval as S  # noqa: E402
import fit as FIT  # noqa: E402

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data") + "/"


def main():
    base = json.load(open(D + "consensus_zoh.json"))["best"]
    runs = [r for r in L.load_runs(min_rows=300, stages=("hang",)) if r["scale"] <= 0.31][::2]
    cases = [("consensus", {}, None), ("kp x0.85", {"kp_scale": base["kp_scale"] * 0.85}, None), ("kp x1.15", {"kp_scale": base["kp_scale"] * 1.15}, None),
             ("kp x1.3", {"kp_scale": base["kp_scale"] * 1.3}, None), ("armature 0.007", {"armature": 0.007}, None), ("armature 0.014", {"armature": 0.014}, None),
             ("armature 0.0234 (XML)", {"armature": 0.0234}, None), ("deadband 0.25 deg", {"deadband_deg": 0.25}, None), ("deadband 0.75 deg", {"deadband_deg": 0.75}, None),
             ("friction 0.08", {"frictionloss": 0.08}, None), ("friction 0.18", {"frictionloss": 0.18}, None), ("duty 0.6", {}, 0.6), ("duty 1.0", {}, 1.0),
             ("delay 10 ms", {"delay_ms": 10.0}, None), ("delay 30 ms", {"delay_ms": 30.0}, None)]
    out = {}
    for name, ch, duty in cases:
        p = dict(base, **ch)
        st = FIT.setting_for("rigid_zoh", p)
        if duty is not None:
            st["duty"] = duty
        res = S.evaluate(st, runs)
        ratio = np.median([np.array(r["sim"][j][0]) / np.maximum(np.array(r["robot"][j][0]), 1e-6) for r in res["runs"] for j in range(12)], axis=0)
        dph = np.median([np.array(r["sim"][j][1]) - np.array(r["robot"][j][1]) for r in res["runs"] for j in range(12)], axis=0)
        shake = np.median([r["q_5_24Hz_sim_deg"][j] / max(r["q_5_24Hz_robot_deg"][j], 1e-6) for r in res["runs"] for j in range(12)])
        out[name] = {"ratio": ratio.tolist(), "dphase": dph.tolist(), "shake_ratio": float(shake)}
        print(f"{name:24s} ratio " + " ".join(f"{x:.2f}" for x in ratio) + " | dphase " + " ".join(f"{x:+.0f}" for x in dph[:5]) + f" | 5-24 Hz motion sim/robot {shake:.2f}", flush=True)
    json.dump(out, open(D + "sensitivity.json", "w"), indent=1)


if __name__ == "__main__":
    main()
