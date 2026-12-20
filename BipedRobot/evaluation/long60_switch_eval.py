"""60-s mid-walk tightening evaluation (u=1 -> u=0 at t=20 s) across 30 walks per seed (10000..10029).
Reuses compare_eval.py utilities to compare rolling windows vs episode-total allowances cleanly.
"""
import argparse, copy, json, os, sys
import numpy as np, torch

V = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(V)
sys.path.insert(0, os.path.dirname(R))
sys.path.insert(0, V)

from BipedRobot.evaluation_suite_v2 import load_env_config
from budget_eval import LoggedEnv
from survive_eval import load_policy

torch.set_num_threads(1)

p = argparse.ArgumentParser()
p.add_argument("arm")
p.add_argument("seed", type=int)
p.add_argument("--walks", type=int, default=30)
p.add_argument("--seed0", type=int, default=10000)
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--switch_step", type=int, default=1000)
p.add_argument("--episode_allowance", type=int, default=0)
p.add_argument("--keep_cumulative", action="store_true",
               help="Preserve cumulative episode deficit across switch instead of resetting deficit to 0.")
p.add_argument("--outdir", default="compare_long60_sw")
p.add_argument("--tag", default="")
a = p.parse_args()

N = f"fast_{a.arm}_20261102_seed{a.seed}"
D = f"{R}/checkpoints/{N}/seed_{a.seed}"
ck = f"{D}/sb3_her_final.pt"
policy, steps = load_policy(ck)

RMIN = np.array([0.001, 0.004, 2.5e-05])
RMAX = np.array([0.05, 0.1, 0.00015])
BETA = 100.0
EW = 100
FLOOR = np.zeros(3)
_tb = load_env_config(f"{R}/runs/{N}/seed_{a.seed}/resolved_config.yaml").get("token_budget") or {}
if _tb.get("rate_min") is not None and max(_tb["rate_min"]) < 5 and not _tb.get("cat"):
    RMIN = np.array(_tb["rate_min"], float)
    RMAX = np.array(_tb["rate_max"], float)
    BETA = float(_tb.get("burst_steps", 100))
    FLOOR = np.array(_tb.get("capacity_floor", [0.0] * 3), float)
    EW = int(_tb.get("window_steps", 100))


def exact_check_slice(C_slice, u):
    if len(C_slice) == 0:
        return None
    r = RMIN * (RMAX / RMIN) ** np.asarray(u, float)
    F = np.vstack((np.zeros((1, 3)), np.cumsum(C_slice, axis=0))) - np.arange(len(C_slice) + 1)[:, None] * r
    pad = np.vstack((np.full((EW, 3), np.inf), F))
    win = np.lib.stride_tricks.sliding_window_view(pad, EW + 1, axis=0)
    d = F - win.min(axis=2)
    B = np.maximum(BETA * r, FLOOR)
    return dict(max_d_over_B=(d.max(axis=0) / B).tolist(), mean_over_r=(C_slice.mean(axis=0) / r).tolist())


def make_env():
    cfg = copy.deepcopy(load_env_config(f"{R}/runs/{N}/seed_{a.seed}/resolved_config.yaml"))
    cfg["realism"], cfg["push_enabled"], cfg["max_episode_steps"] = "medium", False, a.steps
    cfg.setdefault("shaping", {})["reset_velocity"] = False
    env = LoggedEnv(config=cfg, render_mode=None)
    env.reward_mode, env.push_enabled = "track", False
    if a.episode_allowance and getattr(env, "episode_budget", False):
        _sb = env.set_budget

        def _set_budget(u, _sb=_sb, _env=env):
            _sb(u)
            _env._capacity = np.maximum(_env._rate * a.episode_allowance, getattr(_env, "capacity_floor", 0.0))

        env.set_budget = _set_budget
    return env


def run_walk(env, s):
    u0 = np.array([1.0, 1.0, 1.0], np.float32)
    u1 = np.array([0.0, 0.0, 0.0], np.float32)
    goal = np.array([0.1, 0.0, 0.0, *u0], np.float32)
    env.log = []
    o, _ = env.reset(seed=s, options={"desired_goal": goal})
    C = []
    fell = False
    fell_step = None
    for k in range(a.steps):
        if k == a.switch_step:
            saved_def = env._deficit.copy()
            env.set_budget(u1)
            if a.keep_cumulative and getattr(env, "episode_budget", False):
                env._deficit = saved_def
            o["desired_goal"] = np.concatenate((o["desired_goal"][:3], u1)).astype(np.float32)
            # Keep observed bucket level synchronized with updated deficit/capacity on switch step
            if env._levels_ready and "observation" in o:
                obs_raw = o["observation"][:-env.n_cost]
                o["observation"] = np.concatenate((obs_raw, env.bucket_levels())).astype(np.float32)
        o, _, term, trunc, info = env.step(np.asarray(policy(o), np.float32))
        C.append(info["budget_cost"])
        if term:
            fell = True
            fell_step = k
            break
        if trunc:
            break
    return dict(fell=fell, fell_step=fell_step, C=np.array(C, np.float64))


env = make_env()
falls_total, reached_sw, falls_post = 0, 0, 0
block_costs_vs_r0 = []
post_win_ok = []
pre_win_ok = []
post_means_r0 = []

r0_vec = RMIN  # rate at u=0

for s in range(a.seed0, a.seed0 + a.walks):
    res = run_walk(env, s)
    C = res["C"]
    if res["fell"]:
        falls_total += 1
        pre_win_ok.append(0.0)
        if res["fell_step"] >= a.switch_step:
            reached_sw += 1
            falls_post += 1
            post_win_ok.append(0.0)
    else:
        reached_sw += 1
        # 6 blocks of 500 steps (block 0 skips first 100 steps like compare_eval)
        b_norm = [float((C[(100 if b == 0 else b * 500):(b + 1) * 500].mean(axis=0) / r0_vec).mean())
                  for b in range(6)]
        block_costs_vs_r0.append(b_norm)
        ex_pre = exact_check_slice(C[100:a.switch_step], [1.0, 1.0, 1.0])
        ex_post = exact_check_slice(C[a.switch_step + 100:a.steps], [0.0, 0.0, 0.0])
        pre_win_ok.append(1.0 if (ex_pre and max(ex_pre["max_d_over_B"]) <= 1.0) else 0.0)
        post_win_ok.append(1.0 if (ex_post and max(ex_post["max_d_over_B"]) <= 1.0) else 0.0)
        post_means_r0.append((C[a.switch_step + 100:a.steps].mean(axis=0) / r0_vec).tolist())

env.close()

out = dict(
    arm=a.arm,
    seed=a.seed,
    tag=a.tag,
    episode_allowance=a.episode_allowance,
    keep_cumulative=bool(a.keep_cumulative),
    walks=a.walks,
    up_total=1.0 - falls_total / a.walks,
    reached_switch=reached_sw,
    up_post_given_reached=(reached_sw - falls_post) / reached_sw if reached_sw else 0.0,
    n_complete=len(block_costs_vs_r0),
    pre_window_ok_u1=float(np.mean(pre_win_ok)) if pre_win_ok else 0.0,
    post_window_ok_u0=float(np.mean(post_win_ok)) if post_win_ok else 0.0,
    block_cost_mean_over_r0=np.mean(block_costs_vs_r0, axis=0).tolist() if block_costs_vs_r0 else None,
    post_mean_cost_over_r0=np.mean(post_means_r0, axis=0).tolist() if post_means_r0 else None,
)
os.makedirs(f"{V}/{a.outdir}", exist_ok=True)
out_path = f"{V}/{a.outdir}/{a.arm}_s{a.seed}{a.tag}.json"
json.dump(out, open(out_path, "w"), indent=1)
print(json.dumps(out))
