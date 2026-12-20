"""Judge ROUND 26 (r18bGRcaps, seeds 11-13) by the rules registered on 26 Nov 13:03 (WORKING_RULES.md), each on at least 2 of 3 seeds:
R1 realistic harsh line (heading_integral_eval.py LINE harsh, KI 0, 20 s, seeds 9950-9959) upright at least 8/10 at u 1 and 0.5 and at least 9/10 at u 0;
R2 H1 and H3 on the robot-like line (heading_eval.py, 20 s): median |heading| at most 15 deg at each u, upright 10/10 each u, forward at least 1.6 m at u 1;
R3 H4: commanded shake lower after the 1 -> 0 switch; R4 owner's 8 Nov limits (gaitlim/*.txt says WITHIN at every u); R5 evaluation-line speed at u 1
at least 0.08 m/s (compare_r18b). Pick: among seeds meeting R1-R5, the highest R1 upright at u 1. Also prints the worst line (read only). 27 Nov 2026."""
import json
import os

import numpy as np

V = os.path.dirname(os.path.abspath(__file__))
ARM = os.environ.get("ARM", "r18bGRcaps")
cands, n = [], {k: 0 for k in ("R1", "R2", "R3", "R4", "R5")}
for s in (11, 12, 13):
    hz = json.load(open(f"{V}/hint/{ARM}_s{s}_ki0_9950_harsh.json"))["settings"]
    wz = json.load(open(f"{V}/hint/{ARM}_s{s}_ki0_9950_worst.json"))["settings"]
    hd = json.load(open(f"{V}/heading/{ARM}_s{s}.json"))["settings"]
    cp = json.load(open(f"{V}/compare_r18b/deploylong7m{ARM}_s{s}.json"))
    gl = open(f"{V}/gaitlim/{ARM}_s{s}.txt").read()
    up_h = [hz[u]["upright"] for u in ("u1", "u0.5", "u0")]
    up_w = [wz[u]["upright"] for u in ("u1", "u0.5", "u0")]
    med = [hd[u]["median_abs_heading_20s"] for u in ("u1", "u0.5", "u0")]
    upr = [hd[u]["upright"] for u in ("u1", "u0.5", "u0")]
    fwd = hd["u1"]["mean_forward_20s"]
    w = np.array([x["cmd_shake"] for x in hd["switch_1_to_0"]["walks"] if x.get("cmd_shake")])
    sh = (w[:, 0].mean(), w[:, 1].mean())
    ev = {r["u"][0]: r for r in cp["results"] if r["condition"] == "evaluation" and len(set(r["u"])) == 1}
    hl = {r["u"][0]: r["up"] for r in cp["results"] if r["condition"] == "robot-like"}
    spd = ev[1.0]["speed"]
    within = [ln for ln in gl.split("\n") if "8 Nov limits" in ln]
    R = dict(R1=up_h[0] >= 8 and up_h[1] >= 8 and up_h[2] >= 9,
             R2=all(m is not None and m <= 15 for m in med) and all(x >= 1.0 for x in upr) and fwd >= 1.6,
             R3=sh[1] < sh[0], R4=len(within) == 3 and all("WITHIN" in ln for ln in within), R5=spd >= 0.08)
    for k in n:
        n[k] += R[k]
    f = lambda x: "-" if x is None else f"{x:.0f}"
    print(f"{ARM} s{s}: realistic harsh upright {'/'.join(map(str, up_h))} of 10; worst line {'/'.join(map(str, up_w))}; robot-like 20 s median |heading| {' / '.join(f(m) for m in med)} deg, "
          f"upright {'/'.join(str(round(x * 10)) for x in upr)}, forward {fwd:.2f} m; shake 1->0 {sh[0]:.2f} -> {sh[1]:.2f}; eval speed u1 {spd:.3f} m/s; "
          f"compare harsh u1/0.5/0 {hl.get(1.0, 0):.0%}/{hl.get(0.5, 0):.0%}/{hl.get(0.0, 0):.0%}  {R}")
    for ln in within:
        print("    " + ln.split(":", 1)[1].strip()[:170])
    if all(R.values()):
        cands.append((up_h[0], arm_seed := (ARM, s)))
print({k: f"{v}/3 {'MET' if v >= 2 else 'NOT MET'}" for k, v in n.items()})
print("Seeds meeting R1-R5:", [f"{a} s{s}" for _, (a, s) in sorted(cands, reverse=True)] or "none")
