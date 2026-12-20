#!/usr/bin/env python3
"""Run one MuJoCo walking rollout, open the interactive 3D viewer (when a display is available),
record a fallback animated GIF when headless, and save step-by-step CSV + JSON logs.

Examples:
    python scripts/watch_walk.py
    python scripts/watch_walk.py --arm deploylong7mr17w --seed 11 --seconds 10
    python scripts/watch_walk.py --arm deploylong7mr17w --seed 11 --switch "1,1,1>0,0,0" --seconds 12
    python scripts/watch_walk.py --arm deploylong7mc17ep --seed 11 --gif
"""
from __future__ import annotations

import argparse
import copy
import csv
import glob
import json
import os
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "BipedRobot"
EVAL_DIR = PKG_DIR / "evaluation"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(EVAL_DIR))

from BipedRobot.evaluation_suite_v2 import (  # noqa: E402
    GRAVITY,
    LEG_BODIES,
    _foot_vertices,
    _substep_state,
    load_env_config,
    render_trace_gif,
)
from budget_eval import LoggedEnv  # noqa: E402
from survive_eval import load_policy  # noqa: E402


def _resolve_checkpoint(arm: str, seed: int) -> tuple[Path, Path]:
    cands = [
        f"fast_{arm}_20261102_seed{seed}",
        f"fast_deploylong7m{arm}_20261102_seed{seed}",
        arm,
        f"{arm}_seed{seed}",
    ]
    run_name = None
    for n in cands:
        if (PKG_DIR / "checkpoints" / n / f"seed_{seed}").is_dir():
            run_name = n
            break
    if run_name is None:
        matches = sorted(glob.glob(str(PKG_DIR / "checkpoints" / f"*{arm}*_seed{seed}" / f"seed_{seed}")))
        if matches:
            run_name = Path(matches[0]).parent.name
    if run_name is None:
        raise FileNotFoundError(f"Could not find checkpoint for arm={arm!r}, seed={seed} under {PKG_DIR / 'checkpoints'}")

    ckpt_dir = PKG_DIR / "checkpoints" / run_name / f"seed_{seed}"
    ckpt = ckpt_dir / ("ppo_final.zip" if "ppo" in arm else "sb3_her_final.pt")
    rc = PKG_DIR / "runs" / run_name / f"seed_{seed}" / "resolved_config.yaml"
    return ckpt, rc


def _has_display() -> bool:
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", default="deploylong7mr17w", help="Checkpoint arm name (default: deploylong7mr17w)")
    p.add_argument("--seed", type=int, default=11, help="Training seed (default: 11)")
    p.add_argument("--walk-seed", type=int, default=9800, help="MuJoCo rollout seed (default: 9800)")
    p.add_argument("--command", type=float, default=0.10, help="Forward speed command in m/s (default: 0.10)")
    p.add_argument("--u", default="1,1,1", help="Initial budget triple u=(flight,slip,shake) (default: 1,1,1)")
    p.add_argument("--switch", default=None, help='Optional mid-walk switch e.g. "1,1,1>0,0,0"')
    p.add_argument("--switch-s", type=float, default=5.0, help="Time in seconds for mid-walk switch (default: 5.0)")
    p.add_argument("--seconds", type=float, default=10.0, help="Walk duration in seconds (default: 10.0)")
    p.add_argument("--realism", choices=["easy", "medium", "full"], default="medium", help="Simulation realism preset (default: medium)")
    p.add_argument("--push", action="store_true", help="Enable lateral disturbances from resolved config")
    p.add_argument("--no-viewer", action="store_true", help="Disable live MuJoCo 3D viewer window")
    p.add_argument("--gif", action="store_true", help="Always save an animated walk_preview.gif alongside logs")
    p.add_argument("--log-dir", default=str(REPO_ROOT / "sim_logs"), help="Root directory for saving walk logs")
    args = p.parse_args()

    ckpt, rc = _resolve_checkpoint(args.arm, args.seed)
    policy, _ = load_policy(str(ckpt))
    max_steps = int(round(args.seconds * 50))
    cfg = copy.deepcopy(load_env_config(rc))
    cfg["realism"] = args.realism
    cfg["push_enabled"] = bool(args.push)
    cfg["max_episode_steps"] = max_steps
    cfg.setdefault("shaping", {})["reset_velocity"] = False

    env = LoggedEnv(config=cfg, render_mode=None)
    env.reward_mode = "track"
    env.push_enabled = bool(args.push)
    env.log = []

    if args.switch:
        sw = args.switch.replace(":", ">")
        left, right = sw.split(">")
        u0 = np.array([float(x) for x in left.split(",")], np.float32)
        u1 = np.array([float(x) for x in right.split(",")], np.float32)
        switch_step = int(round(args.switch_s * 50))
    else:
        u0 = np.array([float(x) for x in args.u.split(",")], np.float32)
        u1 = None
        switch_step = -1

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_out = Path(args.log_dir) / f"watch_{args.arm}_s{args.seed}_{stamp}"
    run_out.mkdir(parents=True, exist_ok=True)
    csv_path = run_out / "walk_log.csv"
    summary_path = run_out / "summary.json"
    gif_path = run_out / "walk_preview.gif"

    print(f"Policy     : {ckpt.relative_to(REPO_ROOT)}")
    print(f"Log folder : {run_out}", flush=True)

    use_viewer = (not args.no_viewer) and _has_display()
    viewer_ctx = nullcontext(None)
    if use_viewer:
        try:
            import importlib
            mj_viewer = importlib.import_module("mujoco.viewer")
            obs, _ = env.reset(seed=args.walk_seed, options={"desired_goal": np.array([args.command, 0.0, 0.0, *u0], np.float32)})
            viewer_ctx = mj_viewer.launch_passive(env.model, env.data)
        except Exception as exc:
            print(f"Live viewer unavailable ({exc}); running headless and saving animated GIF preview instead.", flush=True)
            use_viewer = False
            obs, _ = env.reset(seed=args.walk_seed, options={"desired_goal": np.array([args.command, 0.0, 0.0, *u0], np.float32)})
    else:
        if not args.no_viewer:
            print("No graphical display detected; running headless and saving animated GIF preview instead.", flush=True)
        obs, _ = env.reset(seed=args.walk_seed, options={"desired_goal": np.array([args.command, 0.0, 0.0, *u0], np.float32)})

    record_gif = bool(args.gif or not use_viewer)
    foot_verts = _foot_vertices(env) if record_gif else None
    body_ids = (
        {name: mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, name) for leg in LEG_BODIES.values() for name in leg}
        if record_gif else {}
    )
    trace = []

    x0, y0 = float(env.data.qpos[0]), float(env.data.qpos[1])
    u_cur = u0.copy()
    fell = False
    rows = []

    with viewer_ctx as viewer:
        if viewer is not None:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = env.torso_body_id
            viewer.cam.distance = 1.25
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -18.0
            viewer.sync()

        t_wall = time.perf_counter()
        for k in range(max_steps):
            if viewer is not None and not viewer.is_running():
                break
            if u1 is not None and k == switch_step:
                u_cur = u1.copy()
                env.set_budget(u_cur)
                obs["desired_goal"] = np.concatenate((obs["desired_goal"][:3], u_cur)).astype(np.float32)
                print(f"[t={k * 0.02:.2f}s] Switched budget u -> {u_cur.tolist()}", flush=True)

            action = np.asarray(policy(obs), np.float32)
            obs, _, term, trunc, info = env.step(action)
            c = np.asarray(info["budget_cost"], float)
            w, qx, qy, _ = env.data.qpos[3:7]
            tilt_deg = float(np.degrees(np.arccos(np.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0))))
            rows.append([
                k, round(k * 0.02, 3),
                round(float(env.data.qpos[0] - x0), 5),
                round(float(env.data.qpos[1] - y0), 5),
                round(float(env.data.qpos[2]), 5),
                round(float(env.data.qvel[0]), 5),
                round(tilt_deg, 3),
                round(float(u_cur[0]), 3), round(float(u_cur[1]), 3), round(float(u_cur[2]), 3),
                round(float(c[0]), 6), round(float(c[1]), 6), round(float(c[2]), 6),
                int(bool(info["budget_overdrawn"])),
            ])
            if record_gif:
                sub = _substep_state(env, foot_verts)
                trace.append({
                    "bodies": {n: env.data.xpos[i].copy() for n, i in body_ids.items()},
                    "fn": sub["fn"].copy(),
                    "clear": sub["clear"].copy(),
                })
            if viewer is not None:
                viewer.sync()
                t_wall += env.dt
                sleep_s = t_wall - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)
            if term:
                fell = True
                break
            if trunc:
                break

    dist_x = float(env.data.qpos[0] - x0)
    dur_s = len(rows) * env.dt
    mean_speed = dist_x / dur_s if dur_s > 0 else 0.0
    mean_costs = np.mean([r[10:13] for r in rows], axis=0).tolist() if rows else [0.0, 0.0, 0.0]

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "step", "t_s", "x_m", "y_m", "z_m", "vx_m_s", "tilt_deg",
            "u_flight", "u_slip", "u_shake", "cost_flight", "cost_slip", "cost_shake", "overdrawn",
        ])
        w.writerows(rows)

    summary = {
        "arm": args.arm,
        "seed": args.seed,
        "checkpoint": str(ckpt.relative_to(REPO_ROOT)),
        "resolved_config": str(rc.relative_to(REPO_ROOT)),
        "walk_seed": args.walk_seed,
        "command_vx": args.command,
        "u_initial": u0.tolist(),
        "u_switch": u1.tolist() if u1 is not None else None,
        "switch_s": args.switch_s if u1 is not None else None,
        "realism": args.realism,
        "steps": len(rows),
        "duration_s": round(dur_s, 3),
        "upright": not fell,
        "distance_x_m": round(dist_x, 4),
        "mean_speed_m_s": round(mean_speed, 4),
        "mean_cost_per_step": [round(float(x), 6) for x in mean_costs],
    }
    if record_gif and trace:
        weight_n = float(np.sum(env.model.body_mass)) * GRAVITY
        title = f"{args.arm} s{args.seed} | {mean_speed:.3f} m/s"
        render_trace_gif(trace, gif_path, title=title, every=2, weight_n=weight_n)
        summary["gif"] = str(gif_path.name)

    env.close()
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"\nWalk finished: upright={summary['upright']} | duration={summary['duration_s']:.2f}s | "
        f"distance={summary['distance_x_m']:.3f}m | speed={summary['mean_speed_m_s']:.3f}m/s | "
        f"mean_costs={summary['mean_cost_per_step']}"
    )
    print(f"Logs saved to: {run_out}")
    print(f"  - Telemetry CSV : {csv_path}")
    print(f"  - Summary JSON  : {summary_path}")
    if record_gif and gif_path.exists():
        print(f"  - Walk GIF      : {gif_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
