"""How much the code's interpolated delay filters the command, against a pure (ZOH) delay, with a given servo setting (CPU).
For delays 0-60 ms: band gain of the simulated joints (ARX, target -> angle), median over the 19 hanging 30% runs and all joints, interpolated and ZOH.
Usage: delay_mode.py FITJSON[:model]. Output ../data/delay_mode.json"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import sflib as L  # noqa: E402
import sim_eval as S  # noqa: E402
import fit as FIT  # noqa: E402

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data") + "/"


def main():
    fn, _, model = sys.argv[1].partition(":")
    fj = json.load(open(D + fn))
    base = FIT.setting_for(model or fj["model"], fj["best"])
    base.pop("torque_coupled", None)
    runs = [r for r in L.load_runs(min_rows=300, stages=("hang",)) if r["scale"] <= 0.31][::2]
    out = {"servo": fj["best"], "runs": [r["name"] for r in runs], "rows": []}
    for d in (0, 10, 20, 30, 40, 50, 60):
        row = {"delay_ms": d}
        for zoh in (False, True):
            res = S.evaluate(dict(base, delay_s=d / 1000.0, zoh=zoh), runs)
            g = np.median([np.array(r["sim"][j][0]) for r in res["runs"] for j in range(12)], axis=0)
            rg = np.median([np.array(r["robot"][j][0]) for r in res["runs"] for j in range(12)], axis=0)
            ph = np.median([np.array(r["sim"][j][1]) - np.array(r["robot"][j][1]) for r in res["runs"] for j in range(12)], axis=0)
            row["zoh" if zoh else "interp"] = {"gain": g.tolist(), "ratio_to_robot": (g / rg).tolist(), "dphase_deg": ph.tolist()}
        out["rows"].append(row)
        print(f"delay {d:2d} ms | interp gain " + " ".join(f"{x:.2f}" for x in row["interp"]["gain"]) + " | zoh gain " + " ".join(f"{x:.2f}" for x in row["zoh"]["gain"])
              + " | dphase interp " + " ".join(f"{x:+.0f}" for x in row["interp"]["dphase_deg"][:4]) + " zoh " + " ".join(f"{x:+.0f}" for x in row["zoh"]["dphase_deg"][:4]), flush=True)
    json.dump(out, open(D + "delay_mode.json", "w"), indent=1)


if __name__ == "__main__":
    main()
