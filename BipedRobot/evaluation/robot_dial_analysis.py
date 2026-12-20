"""Knob test on the real robot (step 5 of robot_test_24nov/README.md), analysed by the rule registered 24 Nov 2026 before any robot run.
Reads run_policy.py result folders (log.csv + summary.json); keeps runs of stage supported or ground with a --budget-switch. Per run, over the 5 s
before the switch (switch - 5 s to switch) and the 5 s after it (switch + 1 s to switch + 6 s), both after the action ramp:
  commanded shake = 5-25 Hz rms of the joint targets, measured shake = 5-25 Hz rms of the measured joint angles, each the mean over hip pitch and
  knee of both legs (joints 1, 3, 7, 9), in degrees, as hardware_results.md 2.2; gyro shake = 3-25 Hz rms of the three gyro axes (rad/s);
  heading change = summed gyro z over the window (deg); hottest servo = median over the window of the hottest servo's reading (C).
Rule: the knob works on the robot if measured shake is lower after a 1 -> 0 switch in at least 2 of 3 runs AND higher after a 0 -> 1 switch in at
least 2 of 3 runs; commanded shake is reported the same way. Runs that stop before switch + 6 s are listed and not counted.
29 Nov 2026 correction: the rule was written for three runs per direction, but the code tested "at least 2 runs" whatever the total, so with more
runs it was met almost automatically (the 28 Nov file said MET for 8/9 and 14/22). Now: runs in time order; the rule is judged on the FIRST THREE
counted runs in each direction (2 of 3 each), as registered; also reported, not ruled: the share over all counted runs, a one-sided sign test
(binomial, p = 0.5) and the median before -> after. A JSON with these numbers is written next to the .md (for the paper's robot paragraph).
Usage: robot_dial_analysis.py [--out NAME] RUN_FOLDER [RUN_FOLDER ...]   (e.g. <logs>/robot_runs_25nov/policy_run_*). Writes
robot_dial_<date>.md next to this file."""
import glob
import json
from math import comb
import sys
from datetime import date
from pathlib import Path

import numpy as np

HZ = 50.0
JOINTS = (1, 3, 7, 9)


def band_rms(x, lo, hi):
    """One-sided FFT band rms of each column of x (T, n) between lo and hi Hz."""
    x = np.asarray(x, float)
    X = np.fft.rfft(x - x.mean(axis=0), axis=0); f = np.fft.rfftfreq(len(x), 1.0 / HZ); m = (f >= lo) & (f <= hi)
    return np.sqrt((np.abs(X[m]) ** 2).sum(axis=0) * 2) / len(x)


def window_metrics(cols, rows):
    tgt = np.degrees(rows[:, [cols[f"target_{j}"] for j in JOINTS]]); q = np.degrees(rows[:, [cols[f"q_{j}"] for j in JOINTS]])
    gyro = rows[:, [cols["gyro_x"], cols["gyro_y"], cols["gyro_z"]]]
    return dict(cmd_shake=float(band_rms(tgt, 5, 25).mean()), joint_shake=float(band_rms(q, 5, 25).mean()),
                gyro_shake=float(band_rms(gyro, 3, 25).mean()), heading_deg=float(np.degrees(gyro[:, 2].sum() / HZ)),
                temp_c=float(np.median(rows[:, cols["max_temp_c"]])) if "max_temp_c" in cols else float("nan"))  # median: single corrupted replies read 66-150 C


def analyse(folder):
    folder = Path(folder); s = json.loads((folder / "summary.json").read_text())
    sw = s.get("budget_switch")
    if s.get("stage") not in ("supported", "ground") or not sw:
        return None
    head = (folder / "log.csv").read_text().split("\n", 1)[0].split(",")
    cols = {c: i for i, c in enumerate(head)}
    data = np.loadtxt(folder / "log.csv", delimiter=",", skiprows=1, ndmin=2)
    if data.shape[0] == 0 or data.shape[1] != len(cols):  # 29 Nov: a run with an empty log is listed, not counted
        return dict(run=folder.name, stage=s["stage"], policy=Path(str(s.get("policy_file", "?"))).name, sha=str(s.get("policy_file_sha256", ""))[:12],
                    u0=s.get("budget"), u1=sw["u"], at_s=int(sw["at_step"]) / HZ, stopped=f"empty log ({s.get('stopped')})", lasted_s=0.0, counted=False)
    t, k = data[:, cols["t_s"]], int(sw["at_step"])
    ts = k / HZ
    full = data[:, cols["scale"]] >= data[:, cols["scale"]].max() - 1e-6
    before = data[(t >= ts - 5.0) & (t < ts) & full]; after = data[(t >= ts + 1.0) & (t < ts + 6.0) & full]
    row = dict(run=folder.name, stage=s["stage"], policy=Path(str(s.get("policy_file", "?"))).name, sha=str(s.get("policy_file_sha256", ""))[:12],
               u0=s.get("budget"), u1=sw["u"], at_s=ts, stopped=s.get("stopped"), lasted_s=float(t[-1]) if len(t) else 0.0,
               action_scale=s.get("action_scale"), seconds=s.get("seconds"), speed=s.get("speed"))
    if len(before) < 4.5 * HZ or len(after) < 4.5 * HZ:
        row["counted"] = False
        return row
    row.update(counted=True, before=window_metrics(cols, before), after=window_metrics(cols, after))
    return row


def sign_p(k, n):
    """One-sided sign test: P(at least k of n go the predicted way | p = 0.5)."""
    return sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else float("nan")


def main(paths, name=None):
    paths = sorted(set(paths), key=lambda p: Path(p).name)  # time order (folder names are policy_run_YYYYMMDD_HHMMSS)
    rows = [r for r in (analyse(p) for p in paths if Path(p, "summary.json").exists()) if r]
    out = [f"## Knob test on the robot ({len(rows)} switch runs)", "",
           "| run | policy | switch | lasted (s) | counted | cmd shake before -> after (deg) | measured shake before -> after (deg) | gyro shake (rad/s) | heading before / after (deg) | hottest servo before / after (C) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    verdict, detail = {}, {}
    for r in rows:
        tight = min(r["u1"]) < min(r["u0"]) if isinstance(r["u0"], list) else None
        # 29 Nov: the rule is about 1 -> 0 and 0 -> 1 switches only; any other switch (e.g. 0.5 -> 1) is its own group, reported, not ruled
        lo, hi = (round(min(r["u0"]), 2), round(min(r["u1"]), 2)) if isinstance(r["u0"], list) else (None, None)
        direction = "1 -> 0" if (lo, hi) == (1.0, 0.0) else "0 -> 1" if (lo, hi) == (0.0, 1.0) else f"{lo:g} -> {hi:g}"
        if r["counted"]:
            b, a = r["before"], r["after"]
            out.append(f"| {r['run']} | {r['policy']} | {direction} at {r['at_s']:g} s | {r['lasted_s']:.1f} | yes | {b['cmd_shake']:.2f} -> {a['cmd_shake']:.2f} | "
                       f"{b['joint_shake']:.2f} -> {a['joint_shake']:.2f} | {b['gyro_shake']:.3f} -> {a['gyro_shake']:.3f} | {b['heading_deg']:+.0f} / {a['heading_deg']:+.0f} | {b['temp_c']:.0f} / {a['temp_c']:.0f} |")
            ok = a["joint_shake"] < b["joint_shake"] if tight else a["joint_shake"] > b["joint_shake"]
            verdict.setdefault((r["policy"], direction), []).append(ok)
            detail.setdefault((r["policy"], direction), []).append(dict(run=r["run"], stage=r["stage"], ok=bool(ok), before=b, after=a, tight=bool(tight)))
        else:
            out.append(f"| {r['run']} | {r['policy']} | {direction} at {r['at_s']:g} s | {r['lasted_s']:.1f} | no (stopped: {r['stopped']}) | | | | | |")
    out.append("")
    for (pol, direction), oks in sorted(verdict.items()):
        want = "lower" if detail[(pol, direction)][0]["tight"] else "higher"
        out.append(f"{pol}, {direction}: measured shake {want} after the switch in {sum(oks)} of {len(oks)} counted runs")
    summary = {}
    for pol in sorted({p for p, _ in verdict}):
        d, u = verdict.get((pol, "1 -> 0"), []), verdict.get((pol, "0 -> 1"), [])
        met = len(d) >= 3 and len(u) >= 3 and sum(d[:3]) >= 2 and sum(u[:3]) >= 2
        out.append(f"{pol}: registered rule on the first three counted runs per direction (lower after 1 -> 0 in at least 2 of 3 AND higher after"
                   f" 0 -> 1 in at least 2 of 3): {'MET' if met else ('NOT MET' if len(d) >= 3 and len(u) >= 3 else 'NOT JUDGED (fewer than 3 counted runs)')}"
                   f" (first three: {sum(d[:3])}/{len(d[:3])}, {sum(u[:3])}/{len(u[:3])})")
        summary[pol] = dict(rule_first3_met=bool(met), first3=[sum(d[:3]), sum(u[:3])], directions={})
        groups = [("1 -> 0", d), ("0 -> 1", u)] + [(g, o) for (pp, g), o in sorted(verdict.items()) if pp == pol and g not in ("1 -> 0", "0 -> 1")]
        for direction, oks in groups:
            det = detail.get((pol, direction), [])
            if not det:
                continue
            med = lambda key, when: float(np.median([x[when][key] for x in det]))
            st = {sg: sum(x["stage"] == sg for x in det) for sg in ("supported", "ground")}
            summary[pol]["directions"][direction] = dict(n=len(oks), k=int(sum(oks)), share=sum(oks) / len(oks), sign_p=sign_p(int(sum(oks)), len(oks)),
                joint_before=med("joint_shake", "before"), joint_after=med("joint_shake", "after"), cmd_before=med("cmd_shake", "before"),
                cmd_after=med("cmd_shake", "after"), stages=st, tighten=det[0]["tight"], ruled=direction in ("1 -> 0", "0 -> 1"))
            v = summary[pol]["directions"][direction]
            out.append(f"  {direction}: all counted runs {v['k']}/{v['n']} ({100 * v['share']:.0f}%), one-sided sign test p = {v['sign_p']:.3g}; median measured"
                       f" shake {v['joint_before']:.2f} -> {v['joint_after']:.2f} deg, commanded {v['cmd_before']:.2f} -> {v['cmd_after']:.2f} deg;"
                       f" supported {st['supported']}, ground {st['ground']} (reported, not ruled; {'lower' if v['tighten'] else 'higher'} counts as the knob's way)")
        summary[pol]["runs_total"] = sum(r["policy"] == pol for r in rows)
        summary[pol]["runs_stopped_early"] = sum(r["policy"] == pol and not r["counted"] for r in rows)
        why = {}
        for r in rows:
            if r["policy"] == pol and not r["counted"]:
                k = str(r.get("stopped", "")).lower()
                k = "tilt" if "tilt" in k else "voltage" if "voltage" in k else "empty log" if "empty log" in k else "interrupted" if "interrupt" in k else "other"
                why[k] = why.get(k, 0) + 1
        summary[pol]["not_counted_why"] = why
        mine = [r for r in rows if r["policy"] == pol]
        for key in ("action_scale", "seconds", "speed", "at_s"):
            vals = [r.get(key) for r in mine if isinstance(r.get(key), (int, float))]
            summary[pol][key + "_range"] = [min(vals), max(vals)] if vals else None
        summary[pol]["stages_all"] = {sg: sum(r["stage"] == sg for r in mine) for sg in ("supported", "ground")}
        summary[pol]["dates"] = sorted({r["run"].split("_")[2] for r in mine})
    text = "\n".join(out) + "\n"
    stem = name or f"robot_dial_{date.today():%Y-%m-%d}"
    Path(__file__).with_name(f"{stem}.md").write_text(text)
    Path(__file__).with_name(f"{stem}.json").write_text(json.dumps(summary, indent=1))
    print(text)


if __name__ == "__main__":
    args = sys.argv[1:]
    name = None
    if args[:1] == ["--out"]:
        name, args = args[1], args[2:]
    main([p for a in args for p in glob.glob(a)], name)
