#!/usr/bin/env python3
"""Direct MuJoCo simulation evaluation entrypoint for included checkpoints.

Examples:
    python scripts/evaluate_sim.py --list
    python scripts/evaluate_sim.py --arm deploylong7mr17w --seed 11 --walks 5
    python scripts/evaluate_sim.py --arm deploylong7mr17w --seed 11 --walks 5 --switch 1,1,1>0,0,0
    python scripts/evaluate_sim.py --arm deploylong7mc17ep --seed 11 --walks 5 --u 1,1,1 0.5,0.5,0.5 0,0,0
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = REPO_ROOT / "BipedRobot" / "checkpoints"
EVAL_SCRIPT = REPO_ROOT / "BipedRobot" / "evaluation" / "compare_eval.py"


def list_checkpoints() -> None:
    arms = defaultdict(list)
    for arm_dir in sorted(CKPT_DIR.iterdir()):
        if not arm_dir.is_dir():
            continue
        base = arm_dir.name
        if "_seed" in base:
            prefix = base.split("_seed")[0]
            if prefix.startswith("fast_") and prefix.endswith("_20261102"):
                prefix = prefix[len("fast_"):-len("_20261102")]
        else:
            prefix = base
        for sd in sorted(arm_dir.iterdir()):
            if sd.is_dir() and ((sd / "sb3_her_final.pt").is_file() or (sd / "ppo_final.zip").is_file()):
                seed = sd.name.replace("seed_", "")
                arms[prefix].append(seed)
    print(f"Available checkpoint arms under {CKPT_DIR.relative_to(REPO_ROOT)} ({len(arms)} arms):")
    for arm, seeds in sorted(arms.items()):
        print(f"  {arm:42s} seeds: {', '.join(seeds)}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="List all available checkpoint arms and seeds")
    p.add_argument("--arm", default="deploylong7mr17w", help="Checkpoint arm name (default: deploylong7mr17w)")
    p.add_argument("--seed", type=int, default=11, help="Training seed (default: 11)")
    p.add_argument("--walks", type=int, default=5, help="Number of deterministic MuJoCo evaluation episodes (default: 5)")
    p.add_argument("--u", nargs="+", default=["1,1,1", "0.5,0.5,0.5", "0,0,0"], help="Budget triples u=(flight,slip,shake)")
    p.add_argument("--switch", nargs="*", default=[], help="Optional mid-walk switch e.g. 1,1,1>0,0,0")
    p.add_argument("--command", type=float, default=0.1, help="Forward speed command m/s (default: 0.1)")
    p.add_argument("--steps", type=int, default=500, help="Episode length in 50 Hz control steps (default: 500 = 10 s)")
    p.add_argument("--robot", action="store_true", help="Also run simulated hardware-mismatch line (play + delay)")
    p.add_argument("--push", action="store_true", help="Enable lateral pushes from resolved config")
    p.add_argument("--view", action="store_true", help="Launch visual simulation viewer + CSV/GIF logger via scripts/watch_walk.py")
    p.add_argument("--outdir", default=str(REPO_ROOT / "sim_logs"), help="Output directory for evaluation JSON logs (default: sim_logs/)")
    args = p.parse_args()

    if args.list:
        list_checkpoints()
        return 0

    if args.view:
        wcmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "watch_walk.py"),
            "--arm", args.arm,
            "--seed", str(args.seed),
            "--command", str(args.command),
            "--seconds", f"{args.steps * 0.02:.2f}",
            "--u", args.u[0],
            "--log-dir", args.outdir,
        ]
        if args.switch:
            wcmd += ["--switch", args.switch[0].replace(":", ">")]
        if args.push:
            wcmd.append("--push")
        return subprocess.run(wcmd, cwd=str(REPO_ROOT)).returncode

    cmd = [
        sys.executable,
        str(EVAL_SCRIPT),
        args.arm,
        str(args.seed),
        "--walks", str(args.walks),
        "--command", str(args.command),
        "--steps", str(args.steps),
        "--outdir", args.outdir,
        "--u", *args.u,
    ]
    if args.switch:
        cmd += ["--switch", *[s.replace(":", ">") for s in args.switch]]
    if args.robot:
        cmd.append("--robot")
    if args.push:
        cmd.append("--push")

    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    print("Running:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
    if proc.returncode == 0:
        print(f"\nSaved JSON report to: {Path(args.outdir) / f'{args.arm}_s{args.seed}.json'}")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
