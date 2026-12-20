"""Judge ROUND 23 (r18bGcaps, r18cGcaps, seeds 11-13) by the rules registered on 25 Nov 04:50 (WORKING_RULES.md): H1-H4 as ROUND 22, plus H5.
H1 median |heading| at 20 s at most 15 deg at every u, on 2 of 3 seeds. H2 median |heading| below r18b's on the same seed at u 1 and u 0, on 3 of 3.
H3 at least 9 of 10 upright at each u and at least 1.6 m forward at u 1 (per seed). H4 commanded shake lower after the 1 -> 0 switch, on 2 of 3.
H5 harsh line (robot-like condition in compare_r18b) upright at least 85% at u 1 and u 0.5, on 2 of 3. Pick: among seeds meeting H1, H3, H4, H5,
the highest harsh-line upright at u 1, ties by the lower max |heading| at u 1. Reads heading/*.json and compare_r18b/*.json. 25 Nov 2026."""
import json
import os

import numpy as np

V = os.path.dirname(os.path.abspath(__file__))
U = ("u1", "u0.5", "u0")


def heading(arm, s):
    return json.load(open(f"{V}/heading/{arm}_s{s}.json"))["settings"]


def harsh(arm, s):
    c = json.load(open(f"{V}/compare_r18b/deploylong7m{arm}_s{s}.json"))
    return {r["u"][0]: r["up"] for r in c["results"] if r["condition"] == "robot-like"}


def shake(st):
    """Mean commanded shake before and after the 1 -> 0 switch, over the switch walks (cmd_shake = [before, after])."""
    w = np.array([x["cmd_shake"] for x in st["switch_1_to_0"]["walks"] if x.get("cmd_shake")])
    return w[:, 0].mean(), w[:, 1].mean()


cands = []
for arm in ("r18bGcaps", "r18cGcaps"):
    rows, h1, h2, h4, h5 = [], 0, 0, 0, 0
    for s in (11, 12, 13):
        st, base, hl = heading(arm, s), heading("r18b", s), harsh(arm, s)
        med = [st[u]["median_abs_heading_20s"] for u in U]
        up = [st[u]["upright"] for u in U]
        fwd = st["u1"]["mean_forward_20s"]
        b, a = shake(st)
        c1 = all(m <= 15 for m in med)
        c2 = med[0] < base["u1"]["median_abs_heading_20s"] and med[2] < base["u0"]["median_abs_heading_20s"]
        c3 = all(x >= 0.9 for x in up) and fwd >= 1.6
        c4 = a < b
        c5 = hl.get(1.0, 0) >= 0.85 and hl.get(0.5, 0) >= 0.85
        h1 += c1; h2 += c2; h4 += c4; h5 += c5
        rows.append((s, c3))
        print(f"{arm} s{s}: median |heading| u1/0.5/0 {med[0]:.0f} / {med[1]:.0f} / {med[2]:.0f} deg (max at u1 {st['u1']['max_abs_heading_20s']:.0f}); "
              f"r18b same seed {base['u1']['median_abs_heading_20s']:.0f} / {base['u0']['median_abs_heading_20s']:.0f}; upright {'/'.join(str(round(x * 10)) for x in up)} of 10; "
              f"forward u1 {fwd:.2f} m; cmd shake 1->0 {b:.2f} -> {a:.2f} deg; harsh line u1/0.5/0 {hl.get(1.0, 0):.0%} / {hl.get(0.5, 0):.0%} / {hl.get(0.0, 0):.0%}  "
              f"[H1 {c1}, H2 {c2}, H3 {c3}, H4 {c4}, H5 {c5}]")
        if c1 and c3 and c4 and c5:
            cands.append((hl.get(1.0, 0), -st["u1"]["max_abs_heading_20s"], arm, s))
    n3 = sum(c for _, c in rows)
    print(f"  {arm}: H1 {h1}/3 ({'MET' if h1 >= 2 else 'NOT MET'}), H2 {h2}/3 ({'MET' if h2 == 3 else 'NOT MET'}), H3 {n3}/3 seeds, "
          f"H4 {h4}/3 ({'MET' if h4 >= 2 else 'NOT MET'}), H5 {h5}/3 ({'MET' if h5 >= 2 else 'NOT MET'})")
cands.sort(reverse=True)
print("Seeds meeting H1, H3, H4 and H5:", [f"{a} s{s}" for _, _, a, s in cands] or "none")
print("Pick by the registered rule:", f"{cands[0][2]} s{cands[0][3]}" if cands else "none")
