"""Judge ROUND 24 (r18bGL, r18cGLcaps, seeds 11-13) by the rules registered on 25 Nov 09:49 (WORKING_RULES.md), and apply its pick rule across
rounds 22-24. Per seed: L1 median |heading| at 60 s at most 10 deg at each of u 1, 0.5, 0 (sensor offset); L2 at least 9 of 10 upright in every 60-s
setting, both conditions; L3 mean forward at u 1 at least 4.8 m in 60 s (offset); L4 commanded shake lower after the 1 -> 0 switch (heading_eval);
L5 harsh-line upright at least 85% at u 1 and u 0.5 (judged for r18cGLcaps). Arm verdicts for L1, L2, L4, L5 need 2 of 3 seeds.
Pick: among seeds of any round-22-24 arm meeting L1-L4 (and L5 for r18cGLcaps), the highest harsh-line upright at u 1, ties by the lower median
|heading| at 60 s (u 1). Seeds without a 60-s check are listed as not checked. Reads straight/, heading/, compare_r18b/. 26 Nov 2026."""
import json
import os

import numpy as np

V = os.path.dirname(os.path.abspath(__file__))
U = ("1", "0.5", "0")
ROUND24 = ("r18bGL", "r18cGLcaps")
OTHERS = [("r18bG", s) for s in (11, 12, 13, 14, 15)] + [("r18bG2", s) for s in (11, 12, 13)] + [(a, s) for a in ("r18bGcaps", "r18cGcaps") for s in (11, 12, 13)]


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def seed_row(arm, s):
    st, hd = load(f"{V}/straight/{arm}_s{s}.json"), load(f"{V}/heading/{arm}_s{s}.json")
    cmp_ = load(f"{V}/compare_r18b/deploylong7m{arm}_s{s}.json")
    hl = {r["u"][0]: r["up"] for r in cmp_["results"] if r["condition"] == "robot-like"} if cmp_ else {}
    if hd:
        w = np.array([x["cmd_shake"] for x in hd["settings"]["switch_1_to_0"]["walks"] if x.get("cmd_shake")])
        shake = (w[:, 0].mean(), w[:, 1].mean())
    else:
        shake = (np.nan, np.nan)
    if st is None:
        return dict(arm=arm, seed=s, checked=False, hl=hl, shake=shake)
    S = st["settings"]
    med = [S[f"u{u}_offset"]["median_abs_heading_60s"] for u in U]
    up = [S[f"u{u}_{c}"]["upright"] for c in ("offset", "no_offset") for u in U]
    fwd = S["u1_offset"]["mean_forward_60s"]
    side = [S[f"u{u}_offset"]["median_abs_side_60s"] for u in U]
    L1 = all(m is not None and m <= 10 for m in med)
    L2 = all(x >= 9 for x in up)
    L3 = fwd is not None and fwd >= 4.8
    L4 = shake[1] < shake[0]
    L5 = hl.get(1.0, 0) >= 0.85 and hl.get(0.5, 0) >= 0.85
    return dict(arm=arm, seed=s, checked=True, med=med, up=up, fwd=fwd, side=side, shake=shake, hl=hl, L1=L1, L2=L2, L3=L3, L4=L4, L5=L5)


def fmt(r):
    if not r["checked"]:
        return f"{r['arm']} s{r['seed']}: no 60-s check"
    f = lambda x: "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.0f}"
    return (f"{r['arm']} s{r['seed']}: 60-s median |heading| u1/0.5/0 {' / '.join(f(m) for m in r['med'])} deg; sideways {' / '.join('-' if x is None else f'{x:.2f}' for x in r['side'])} m; "
            f"upright offset {'/'.join(str(x) for x in r['up'][:3])}, no offset {'/'.join(str(x) for x in r['up'][3:])} of 10; forward u1 {r['fwd']:.2f} m; "
            f"cmd shake 1->0 {r['shake'][0]:.2f} -> {r['shake'][1]:.2f}; harsh u1/0.5/0 {r['hl'].get(1.0, 0):.0%} / {r['hl'].get(0.5, 0):.0%} / {r['hl'].get(0.0, 0):.0%}  "
            f"[L1 {r['L1']}, L2 {r['L2']}, L3 {r['L3']}, L4 {r['L4']}, L5 {r['L5']}]")


print("ROUND 24")
for arm in ROUND24:
    rows = [seed_row(arm, s) for s in (11, 12, 13)]
    for r in rows:
        print(" ", fmt(r))
    n = {k: sum(r.get(k, False) for r in rows) for k in ("L1", "L2", "L3", "L4", "L5")}
    v = lambda k: "MET" if n[k] >= 2 else "NOT MET"
    print(f"  {arm}: L1 {n['L1']}/3 {v('L1')}, L2 {n['L2']}/3 {v('L2')}, L3 {n['L3']}/3 seeds, L4 {n['L4']}/3 {v('L4')}"
          + (f", L5 {n['L5']}/3 {v('L5')}" if arm == "r18cGLcaps" else ""))
print("\nRounds 22-23 seeds, same per-seed tests (for the pick)")
cands = []
for arm, s in [(a, s) for a in ROUND24 for s in (11, 12, 13)] + OTHERS:
    r = seed_row(arm, s)
    if (arm, s) in OTHERS:
        print(" ", fmt(r))
    if r["checked"] and r["L1"] and r["L2"] and r["L3"] and r["L4"] and (r["L5"] or arm != "r18cGLcaps"):
        cands.append((r["hl"].get(1.0, 0), -r["med"][0], arm, s))
cands.sort(reverse=True)
print("\nSeeds meeting L1-L4 (and L5 for r18cGLcaps):", [f"{a} s{s} (harsh u1 {h:.0%})" for h, _, a, s in cands] or "none")
print("Pick by the registered rule:", f"{cands[0][2]} s{cands[0][3]}" if cands else "none")
