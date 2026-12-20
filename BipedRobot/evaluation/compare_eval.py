"""One evaluation for every method in the comparison (12 Nov 2026): budget-HER (swept u), budgets off, Lagrangian, fixed penalty, episode budget, PPO.
Command 0.1 m/s, medium realism, no pushes, 20 walks of 10 s on test seeds 9800-9819, deterministic policy. Per setting: share upright, forward speed,
sideways drift, torso tilt p95, per-step budget costs exactly as the env counts them (flight, slip, jshake), command and joint shake (5-25 Hz), and the
mean cost of every 100-step (2 s) window, stride 10, so any limit can be checked afterwards: the bucket bounds every window, a Lagrangian only the mean.
Optional robot-like line: in-loop gear play 1.75 deg and 40 ms delay. Optional --switch A>B: the budget changes from A to B at step 250 of each walk
(the knob turned while walking); costs and speed are reported before (steps 100-250) and after (300-500). Writes compare/<arm>_s<seed>.json.
Usage: compare_eval.py ARM SEED [--u 1,1,1 0.5,0.5,0.5 ...] [--robot] [--robot_u ...] [--switch 1,1,1>0,0,0 ...] [--walks 20]"""
import argparse, copy, glob, json, os, sys
import numpy as np, torch
V = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(V)
sys.path.insert(0, os.path.dirname(R)); sys.path.insert(0, V)
from BipedRobot.evaluation_suite_v2 import load_env_config
from budget_eval import LoggedEnv
from survive_eval import load_policy
torch.set_num_threads(1)


def _resolve_run_name(arm: str, seed: int) -> str:
    cands = [
        f"fast_{arm}_20261102_seed{seed}",
        f"fast_deploylong7m{arm}_20261102_seed{seed}",
        arm,
        f"{arm}_seed{seed}",
    ]
    for n in cands:
        if os.path.isdir(f"{R}/checkpoints/{n}/seed_{seed}"):
            return n
    matches = sorted(glob.glob(f"{R}/checkpoints/*{arm}*_seed{seed}/seed_{seed}"))
    if matches:
        return os.path.basename(os.path.dirname(matches[0]))
    raise FileNotFoundError(f"Could not find checkpoint for arm={arm!r}, seed={seed} under {R}/checkpoints")


p = argparse.ArgumentParser()
p.add_argument("arm"); p.add_argument("seed", type=int); p.add_argument("--u", nargs="*", default=["1,1,1"]); p.add_argument("--robot", action="store_true")
p.add_argument("--robot_u", nargs="*", default=None); p.add_argument("--switch", nargs="*", default=[]); p.add_argument("--walks", type=int, default=20)
p.add_argument("--command", type=float, default=0.1, help="forward command m/s (12 Nov: the speed-matched control evaluates budgets-off policies at lower commands)"); p.add_argument("--tag", default="", help="suffix for the output file")
p.add_argument("--exact", action="store_true", help="17 Nov 2026: also check every bucket exactly from the per-step costs (steps 100-499, every window up to W, at the r17 rates of u 1, 0.75, 0.5, 0.25, 0 and of each --u setting); adds the key 'exact', changes nothing else")
p.add_argument("--traces", action="store_true", help="17 Nov 2026: for --switch, also save the mean per-step cost and forward position over the complete walks (key 'trace'); changes nothing else")
p.add_argument("--sampled", action="store_true", help="17 Nov 2026: act with sampled actions of the saved actor (exploration noise as in training), torch seed 1234; default deterministic")
p.add_argument("--episode_allowance", type=int, default=0, help="21 Nov 2026: episode-budget arms only: size the per-episode allowance to rate x this many steps instead of rate x the episode length (0 = as the env); additive")
p.add_argument("--steps", type=int, default=500, help="18 Nov 2026: episode length in control steps (default 500 = 10 s); above 500 also reports mean costs per 10-s block (key 'block_cost')")
p.add_argument("--load", action="store_true", help="18 Nov 2026: also report actuator load from step 100: rms joint torque, mean squared torque (copper-loss proxy) and mean |torque x joint speed| (mechanical power), key 'load'")
p.add_argument("--push", action="store_true", help="18 Nov 2026: pushes on during the walks, with the arm's own training push settings (interval and force from its config); default off")
p.add_argument("--seed0", type=int, default=9800, help="first test seed (12 Nov: the primary evaluation uses 10000-10099)"); p.add_argument("--outdir", default="compare", help="output folder relative to evaluation/ (or absolute path)")
a = p.parse_args()
N = _resolve_run_name(a.arm, a.seed); D = f"{R}/checkpoints/{N}/seed_{a.seed}"
ck = f"{D}/ppo_final.zip" if "ppo" in a.arm else f"{D}/sb3_her_final.pt"
policy, steps = load_policy(ck)
if a.sampled:
    from BipedRobot.fast.nets import actor_from_checkpoint
    from BipedRobot.fast.collector import flatten_obs as _flat
    _actor = actor_from_checkpoint(torch.load(ck, map_location="cpu")); torch.manual_seed(1234)

    @torch.no_grad()
    def policy(obs):
        return _actor.sample(torch.as_tensor(_flat(obs))[None])[0][0].numpy()
W, STRIDE = 100, 10
RMIN, RMAX, BETA = np.array([0.001, 0.004, 2.5e-05]), np.array([0.05, 0.1, 0.00015]), 100.0  # round 17's rates and burst (r17w; no capacity floor)
FLOOR = np.zeros(3); EW = 100  # EW: the exact check's window (18 Nov 2026: the arm's own window_steps when budgets are on)
_tb = load_env_config(f"{R}/runs/{N}/seed_{a.seed}/resolved_config.yaml").get("token_budget") or {}
if _tb.get("rate_min") is not None and max(_tb["rate_min"]) < 5 and not _tb.get("cat"):  # CaT arms (one limit each) keep r17's rates, as the other specialists. 18 Nov 2026: budgets on, so judge by the arm's own rates, burst and floor (r18b, r17wSF45); budgets-off arms keep r17's
    RMIN, RMAX, BETA = np.array(_tb["rate_min"], float), np.array(_tb["rate_max"], float), float(_tb.get("burst_steps", 100))
    FLOOR = np.array(_tb.get("capacity_floor", [0.0] * 3), float); EW = int(_tb.get("window_steps", 100))
EXACT_U = (1.0, 0.75, 0.5, 0.25, 0.0)


def exact_check(C, u):
    """Exact bucket check of one episode's per-step costs C (steps 100 on) at budget u: per cost, the largest deficit over capacity, max_t d(t) / B,
    with d(t) = F(t) - min over j in [t - W, t] of F(j), F = cumulative cost - r t, B = BETA r. Below or at 1 means never overdrawn. Also the episode mean / r."""
    r = RMIN * (RMAX / RMIN) ** np.asarray(u, float); C = np.asarray(C, float)[100:]
    if len(C) == 0: return None
    F = np.vstack((np.zeros((1, 3)), np.cumsum(C, axis=0))) - np.arange(len(C) + 1)[:, None] * r
    pad = np.vstack((np.full((EW, 3), np.inf), F))
    win = np.lib.stride_tricks.sliding_window_view(pad, EW + 1, axis=0)  # (T+1, 3, EW+1): F(t-EW..t)
    d = F - win.min(axis=2)
    B = np.maximum(BETA * r, FLOOR)
    return dict(max_d_over_B=(d.max(axis=0) / B).tolist(), mean_over_r=(C.mean(axis=0) / r).tolist())


def band(x, lo=5, hi=25):
    X = np.fft.rfft(x - x.mean(), axis=0); f = np.fft.rfftfreq(len(x), 0.02); m = (f >= lo) & (f <= hi)
    return np.sqrt((np.abs(X[m]) ** 2).sum(axis=0) * 2) / len(x)


def make_env(robot):
    cfg = copy.deepcopy(load_env_config(f"{R}/runs/{N}/seed_{a.seed}/resolved_config.yaml")); cfg["realism"], cfg["push_enabled"], cfg["max_episode_steps"] = "medium", bool(a.push), a.steps
    cfg.setdefault("shaping", {})["reset_velocity"] = False
    if robot: cfg.setdefault("validity", {})["servo_play"] = {"deg": [1.75, 1.75]}
    env = LoggedEnv(config=cfg, render_mode=None); env.reward_mode, env.push_enabled = "track", bool(a.push)
    if robot: env._play_on = True; env.enable_backlash = False; env.enable_delay, env.delay_range, env.nominal_delay = True, (0.04, 0.04), 0.04
    if a.episode_allowance and getattr(env, "episode_budget", False):  # 21 Nov 2026: fixed allowance (e.g. the 500-step training horizon) on longer walks
        _sb = env.set_budget
        def _set_budget(u, _sb=_sb, _env=env):
            _sb(u); _env._capacity = np.maximum(_env._rate * a.episode_allowance, getattr(_env, "capacity_floor", 0.0))
        env.set_budget = _set_budget
    return env


def walk(env, u, s, u_after=None):
    goal = np.array([a.command, 0, 0, *u], np.float32)
    env.log = []; o, _ = env.reset(seed=s, options={"desired_goal": goal}); x0, y0 = float(env.data.qpos[0]), float(env.data.qpos[1])
    C, OD, T, Q, tilt, X = [], [], [], [], [], []; fell = False; LD = []
    for k in range(a.steps):
        if u_after is not None and k == 250:
            env.set_budget(np.asarray(u_after, np.float32))  # the policy sees the new u in its goal from the next observation
            o["desired_goal"] = np.concatenate((o["desired_goal"][:3], np.asarray(u_after, np.float32))).astype(np.float32)
        o, _, term, trunc, info = env.step(np.asarray(policy(o), np.float32))
        w, x, y, z = env.data.qpos[3:7]; tilt.append(float(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))))
        C.append(info["budget_cost"]); OD.append(bool(info["budget_overdrawn"])); X.append(float(env.data.qpos[0]))
        if a.load and k >= 100:
            tau = np.asarray(env.data.actuator_force[env.actuator_ids], float); om = np.asarray([env.data.qvel[j] for j in env.joint_dof_adrs], float)
            LD.append((float(np.mean(tau * tau)), float(np.sum(np.abs(tau * om)))))
        if k >= 100: T.append(env.data.ctrl[env.actuator_ids].copy()); Q.append(env.data.qpos[env.joint_qpos_adrs].copy())
        if term: fell = True; break
        if trunc: break
    return dict(fell=fell, LD=LD, C=np.array(C, np.float64), OD=OD, T=T, Q=Q, tilt=tilt, X=X, x0=x0, y_end=abs(float(env.data.qpos[1]) - y0))


def windows(C):
    """Mean cost of each 100-step window from step 100 on, stride 10: list per cost."""
    C = C[100:]
    if len(C) < W: return [[] for _ in range(3)]
    cs = np.vstack((np.zeros((1, C.shape[1])), np.cumsum(C, axis=0)))
    idx = np.arange(0, len(C) - W + 1, STRIDE)
    return [((cs[idx + W, j] - cs[idx, j]) / W).tolist() for j in range(C.shape[1])]


out = dict(arm=a.arm, seed=a.seed, checkpoint=ck, steps=steps, command=a.command, walks=a.walks, test_seeds=[a.seed0, a.seed0 + a.walks - 1], window_steps=W, window_stride=STRIDE, results=[], switches=[])
plan = [("evaluation", False, a.u)] + ([("robot-like", True, a.robot_u or a.u)] if a.robot else [])
for name, robot, ulist in plan:
    env = make_env(robot)
    for us in ulist:
        u = [float(x) for x in us.split(",")]
        assert len(u) == env.n_cost, (u, env.cost_names)
        Cs, ODs, falls, fwd, side, tilt, CS, JS, WM = [], [], 0, [], [], [], [], [], [[], [], []]
        C0s = []; EX = []; BL = []; BLV = []; LDS = []
        for s in range(a.seed0, a.seed0 + a.walks):
            r = walk(env, u, s)
            if a.exact: EX.append(None if r["fell"] else r["C"])
            if a.load and not r["fell"] and r["LD"]: LDS += r["LD"]
            if len(r["C"]): C0s.append(r["C"])
            falls += r["fell"]; tilt += r["tilt"]
            if len(r["C"]) > 100: Cs.append(r["C"][100:]); ODs += r["OD"][100:]
            if not r["fell"]: fwd.append((r["X"][-1] - r["x0"]) / (a.steps * 0.02)); side.append(r["y_end"])
            if a.steps > 500 and not r["fell"]: BL.append([r["C"][max(100, b0):b0 + 500].mean(axis=0) for b0 in range(0, a.steps, 500)])
            if a.steps > 500 and not r["fell"]: BLV.append([(r["X"][b0 + 499] - r["X"][b0]) / (499 * 0.02) for b0 in range(0, a.steps, 500)])  # 21 Nov 2026: speed per 10-s block
            if len(r["T"]) > 100: CS.append(float(np.degrees(band(np.array(r["T"]))).mean())); JS.append(float(np.degrees(band(np.array(r["Q"]))).mean()))
            for j, wl in enumerate(windows(r["C"])): WM[j] += wl
        C = np.concatenate(Cs) if Cs else np.full((1, 3), np.nan)
        res = dict(condition=name, u=u, cost_names=list(env.cost_names), up=1 - falls / a.walks, speed=float(np.mean(fwd)) if fwd else 0.0, speed_per_walk=fwd,
                   drift_m=float(np.mean(side)) if side else None, tilt_p95_deg=float(np.percentile(tilt, 95)), cost_per_step=[float(v) for v in np.nanmean(C, axis=0)],
                   overdrawn=float(np.mean(ODs)) if ODs else None, cost_per_step_from0=[float(v) for v in np.nanmean(np.concatenate(C0s), axis=0)] if C0s else None, cmd_shake_deg=float(np.mean(CS)) if CS else None, joint_shake_deg=float(np.mean(JS)) if JS else None,
                   window_mean_cost=WM, window_quantiles={q: [float(np.percentile(w, q)) if w else None for w in WM] for q in (50, 90, 99, 100)})
        if LDS:
            L_ = np.array(LDS); res["load"] = dict(tau_sq_mean=float(L_[:, 0].mean()), torque_rms=float(np.sqrt(L_[:, 0].mean())), power_abs_mean_w=float(L_[:, 1].mean()))
        if BLV: res["block_speed"] = np.mean(BLV, axis=0).tolist()  # 21 Nov 2026
        if BL: res["block_cost"] = np.mean(BL, axis=0).tolist()  # per 10-s block (the first from step 100), mean over upright walks
        if a.exact:
            ex = {}
            for ue in list(EXACT_U) + [tuple(u)]:  # the five diagonal budgets, then this setting's own u
                key = ",".join(f"{x:g}" for x in (ue if isinstance(ue, tuple) else (ue,) * 3)); uu = np.array(ue if isinstance(ue, tuple) else (ue,) * 3, float)
                per = [exact_check(c, uu) if c is not None else None for c in EX]
                ok_w = [p_ is not None and max(p_["max_d_over_B"]) <= 1.0 for p_ in per]; ok_a = [p_ is not None and max(p_["mean_over_r"]) <= 1.0 for p_ in per]
                ex[key] = dict(window_ok=float(np.mean(ok_w)), average_ok=float(np.mean(ok_a)),
                               window_ok_per_cost=[float(np.mean([p_ is not None and p_["max_d_over_B"][k] <= 1.0 for p_ in per])) for k in range(3)],
                               max_d_over_B=[p_["max_d_over_B"] if p_ else None for p_ in per])
            res["exact"] = ex
        out["results"].append(res)
        print(f"{a.arm} s{a.seed} {name:10s} u={u}: up {res['up']:.2f} speed {res['speed']:.3f} | costs {np.round(res['cost_per_step'], 6).tolist()} | worst 2 s window {res['window_quantiles'][100]} | shake cmd {res['cmd_shake_deg']} joint {res['joint_shake_deg']}", flush=True)
    env.close()
if a.switch:
    env = make_env(False)
    for sw in a.switch:
        u0, u1 = ([float(x) for x in part.split(",")] for part in sw.split(">"))
        falls, before, after, sp0, sp1 = 0, [], [], [], []; TC, TX = [], []
        for s in range(a.seed0, a.seed0 + a.walks):
            r = walk(env, u0, s, u_after=u1)
            falls += r["fell"]
            if len(r["C"]) >= 500:
                if a.traces: TC.append(np.asarray(r["C"][:500], float)); TX.append(np.asarray(r["X"][:500], float) - r["x0"])
                before.append(r["C"][100:250].mean(axis=0)); after.append(r["C"][300:500].mean(axis=0))
                sp0.append((r["X"][250] - r["X"][100]) / 3.0); sp1.append((r["X"][499] - r["X"][300]) / 4.0)
        res = dict(switch=sw, u_before=u0, u_after=u1, up=1 - falls / a.walks, cost_before=np.mean(before, axis=0).tolist() if before else None, cost_after=np.mean(after, axis=0).tolist() if after else None,
                   speed_before=float(np.mean(sp0)) if sp0 else None, speed_after=float(np.mean(sp1)) if sp1 else None)
        if a.traces and TC: res["trace"] = dict(walks=len(TC), cost=np.mean(TC, axis=0).T.tolist(), x=np.mean(TX, axis=0).tolist())
        out["switches"].append(res)
        print(f"{a.arm} s{a.seed} switch {sw}: up {res['up']:.2f} | cost before {np.round(res['cost_before'] or [], 6).tolist()} after {np.round(res['cost_after'] or [], 6).tolist()} | speed {res['speed_before']} -> {res['speed_after']}", flush=True)
    env.close()
out_dir = a.outdir if os.path.isabs(a.outdir) else f"{V}/{a.outdir}"
os.makedirs(out_dir, exist_ok=True)
json.dump(out, open(f"{out_dir}/{a.arm}_s{a.seed}{a.tag}.json", "w"), indent=1)
