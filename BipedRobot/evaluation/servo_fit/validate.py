"""Held-out validation of fitted servo settings (CPU). For each candidate (a fit_*.json 'best', or the current setting):
  - all hanging 30% runs, and the held-out runs of the 'policy' split (r11ve s12 + r14p s12) and of the 'time' split (odd runs);
  - per joint type and 3-Hz band: simulator median gain, robot quartiles over run x leg, ratio, phase difference; pass marks:
      A: ratio within 0.75-1.25 (the improvements.md S1 line), B: simulator median inside the robot's run x leg quartiles, both for 1-15 Hz
      (15-20 Hz reported, not scored: coherence 0.03-0.24);
  - trace error (sim - robot, high-passed 0.5 Hz) median and 90th percentile, deg;
  - the two 100% hanging runs at duty = torque limit / 1000 and at duty x volts / 12;
  - 6 Nov steps (normalised rms, 5/63/90% times).
Usage: validate.py NAME=fitfile.json[:model] ... ; 'current' for the r17wS setting. Output ../data/validate.json (merged).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import sflib as L  # noqa: E402
import sim_eval as S  # noqa: E402
import step_eval as E  # noqa: E402
import fit as FIT  # noqa: E402

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data") + "/"


def table(res, sel):
    out = {}
    for ti, t in enumerate(L.JTYPES):
        rg, sg, dph, e = [], [], [], []
        for r in res["runs"]:
            if not sel(r):
                continue
            for j in (ti, ti + 6):
                rg.append(r["robot"][j][0])
                sg.append(r["sim"][j][0])
                dph.append(np.array(r["sim"][j][1]) - np.array(r["robot"][j][1]))
                e.append(r["err_hp_deg"][j])
        rg, sg = np.array(rg), np.array(sg)
        q25, rmed, q75 = np.percentile(rg, [25, 50, 75], axis=0)
        smed = np.median(sg, 0)
        ratio = np.median(sg / np.maximum(rg, 1e-6), 0)
        out[t] = {"robot_q25": q25.tolist(), "robot_med": rmed.tolist(), "robot_q75": q75.tolist(), "sim_med": smed.tolist(), "ratio_med": ratio.tolist(),
                  "dphase_med_deg": np.median(dph, 0).tolist(), "passA": [bool(0.75 <= x <= 1.25) for x in ratio[:5]],
                  "passB": [bool(a <= x <= b) for a, x, b in zip(q25[:5], smed[:5], q75[:5])], "err_hp_med_deg": float(np.median(e)),
                  "err_hp_p90_deg": float(np.percentile(e, 90)), "n": int(len(rg))}
    nA = sum(sum(v["passA"]) for v in out.values())
    nB = sum(sum(v["passB"]) for v in out.values())
    return out, nA, nB


def main():
    runs = L.load_runs(min_rows=300, stages=("hang",))
    small = [r for r in runs if r["scale"] <= 0.31]
    large = [r for r in runs if r["scale"] >= 0.99]
    names_policy_hold = {r["name"] for r in small if "r11v_s14" not in r["policy"]}
    names_time_hold = {r["name"] for r in small[1::2]}
    rob = E.robot_curves()
    cands = {}
    for arg in sys.argv[1:]:
        name, spec = arg.split("=", 1)
        if spec == "current":
            cands[name] = S.SETTINGS["cur_d20_runduty"]
        else:
            fn, _, model = spec.partition(":")
            fj = json.load(open(D + fn))
            cands[name] = FIT.setting_for(model or fj["model"], fj["best"])
            cands[name]["params"] = fj["best"]
    allv = json.load(open(D + "validate.json")) if os.path.exists(D + "validate.json") else {}
    for name, st in cands.items():
        st = {k: v for k, v in st.items() if k != "torque_coupled"}
        res = S.evaluate(st, small)
        v = {"setting": st}
        for tag, sel in (("all_30pct", lambda r: True), ("hold_policy", lambda r: r["name"] in names_policy_hold), ("hold_time", lambda r: r["name"] in names_time_hold)):
            tb, nA, nB = table(res, sel)
            v[tag] = {"table": tb, "passA_of_30": nA, "passB_of_30": nB}
            print(f"{name:18s} {tag:12s} A {nA}/30 (ratio 0.75-1.25)  B {nB}/30 (inside robot quartiles) | ratio 1-3..15-20 Hz per joint: "
                  + "; ".join(t[:5] + " " + " ".join(f"{x:.2f}" for x in tb[t]["ratio_med"]) for t in L.JTYPES)
                  + f" | trace err med {np.median([tb[t]['err_hp_med_deg'] for t in tb]):.2f} p90 max {max(tb[t]['err_hp_p90_deg'] for t in tb):.2f} deg", flush=True)
        for dm in ("run", "run_volts"):
            resL = S.evaluate(dict(st, duty=dm), large)
            tb, nA, nB = table(resL, lambda r: True)
            v[f"large_{dm}"] = {"table": tb, "passA_of_30": nA, "duty": [r["duty"] for r in resL["runs"]]}
            print(f"{name:18s} large duty {dm:9s} A {nA}/30 | ratio: " + "; ".join(t[:5] + " " + " ".join(f"{x:.2f}" for x in tb[t]["ratio_med"]) for t in L.JTYPES), flush=True)
        sres, _, _ = E.compare(dict(st, step_delay_s=0.0), rob, quiet=True)
        v["steps"] = sres
        print(f"{name:18s} steps rms mean {np.mean([x['rms'] for x in sres.values()]):.3f} | 5deg sim t5/63/90 "
              + " ".join("/".join(f"{y:.0f}" for y in x["sim_t"]) for k, x in sres.items() if k.startswith("5deg")), flush=True)
        allv[name] = v
    json.dump(allv, open(D + "validate.json", "w"), indent=1)


if __name__ == "__main__":
    main()
