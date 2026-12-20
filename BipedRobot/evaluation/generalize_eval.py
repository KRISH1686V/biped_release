"""Generalization of budget steering (27 Nov 2026; registered in WORKING_RULES before any result). Does the budget knob still lower all three costs
outside the paper's one test setting? The method's policy (ARM SEED) in the paper's evaluation environment (as compare_eval.py: the run's resolved config,
medium realism, 500-step episodes of 10 s, deterministic, costs from step 100), with one condition changed: speed command, floor friction, torso payload,
a sloped floor, or pushes. 20 episodes on new test seeds 40000-40019 at u = 1 and u = 0 (all three budgets). Per u: mean cost per step of flight, slip,
joint shake over steps 100-499 of the episodes that stay up, share upright, mean speed.
Usage: generalize_eval.py ARM SEED COND  ->  general/<arm>_s<seed>_<COND>.json. CPU only, one thread."""
import copy
import json
import math
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import mujoco
import numpy as np
import torch

torch.set_num_threads(1)
V = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V)
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(R))
from BipedRobot.evaluation_suite_v2 import load_env_config  # noqa: E402
from budget_eval import LoggedEnv  # noqa: E402
from survive_eval import load_policy  # noqa: E402

# name: (speed command m/s, floor friction scale or None, torso mass scale or None, floor tilt (axis, deg) or None, pushes)
CONDS = {
    "base": (0.10, None, None, None, False),
    "v06": (0.06, None, None, None, False), "v08": (0.08, None, None, None, False), "v12": (0.12, None, None, None, False), "v14": (0.14, None, None, None, False),
    "fric025": (0.10, 0.25, None, None, False), "fric015": (0.10, 0.15, None, None, False), "fric100": (0.10, 1.0, None, None, False),
    "mass120": (0.10, None, 1.20, None, False), "mass135": (0.10, None, 1.35, None, False),
    "up4": (0.10, None, None, ("y", -4.0), False), "down4": (0.10, None, None, ("y", 4.0), False), "side4": (0.10, None, None, ("x", 4.0), False),
    "push": (0.10, None, None, None, True),
    # added 27 Nov after a one-walk look at 4 deg (not registered; reported as read): 2-deg slopes
    "up2": (0.10, None, None, ("y", -2.0), False), "down2": (0.10, None, None, ("y", 2.0), False), "side2": (0.10, None, None, ("x", 2.0), False),
}
SEEDS, STEPS = range(40000, 40020), 500
# (GEN2, registered 27 Nov evening) uneven ground and contact-model variants: name -> (kind, value)
CONDS2 = {"rough5": ("rough", 0.005), "rough10": ("rough", 0.010), "elliptic": ("cone", "elliptic"), "soft": ("solref", 0.05),
          "stiff": ("solref", 0.01), "euler": ("integrator", "euler")}
for _k in CONDS2:
    CONDS[_k] = (0.10, None, None, None, False)


def rough_field(n, seed):
    """Smooth random bumps in [0, 1] on an n x n grid (5-cm cells): white noise low-passed to about 10-cm features, a flat start patch at 0.5."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfft2(rng.standard_normal((n, n)))
    ky, kx = np.meshgrid(np.fft.fftfreq(n), np.fft.rfftfreq(n), indexing="ij")
    f *= np.exp(-(kx ** 2 + ky ** 2) / (2 * 0.08 ** 2))
    z = np.fft.irfft2(f, s=(n, n)); z = (z - z.min()) / (z.max() - z.min())
    c = n // 2; z[c - 3:c + 4, c - 3:c + 4] = 0.5
    return z


def make_env(arm, seed, cond):
    speed, fric, mass, tilt, push = CONDS[cond]
    kind, val = CONDS2.get(cond, (None, None))
    N = f"fast_{arm}_20261102_seed{seed}"
    cfg = copy.deepcopy(load_env_config(f"{R}/runs/{N}/seed_{seed}/resolved_config.yaml"))
    cfg["realism"], cfg["push_enabled"], cfg["max_episode_steps"] = "medium", bool(push), STEPS
    cfg.setdefault("shaping", {})["reset_velocity"] = False
    if tilt is not None:
        # 27 Nov: MuJoCo 3.2.7 fixes the pose of world geometry when the model is compiled, so the slope is a copy of the model with the floor
        # rotated (general/xml/robot_v2_train_<cond>.xml, meshes from the original folder): about y by -4 deg the floor rises ahead (uphill)
        xml = f"{V}/general/xml/robot_v2_train_{cond}.xml"
        for d in (cfg, cfg.get("validity", {})):
            for k in ("xml_path", "require_xml"):
                if k in d:
                    d[k] = xml
    if kind == "rough":
        # heightfield floor (general/xml/robot_v2_train_rough<mm>.xml): still named "floor", so foot contact and friction randomization apply to it
        xml = f"{V}/general/xml/robot_v2_train_{cond}.xml"
        for d in (cfg, cfg.get("validity", {})):
            for k in ("xml_path", "require_xml"):
                if k in d:
                    d[k] = xml
    env = LoggedEnv(config=cfg, render_mode=None); env.reward_mode, env.push_enabled = "track", bool(push)
    if fric is not None:
        env.dr_friction_range = (fric, fric)
    if mass is not None:
        env.dr_mass_scale_range = (mass, mass)
    if kind == "rough":
        n = int(env.model.hfield_nrow[0]); _reset = env.reset

        def reset(*args, _reset=_reset, **kw):
            s = kw.get("seed")
            env.model.hfield_data[:] = rough_field(n, 12345 if s is None else int(s)).ravel()  # a new field per episode, before the robot lands
            return _reset(*args, **kw)
        env.reset = reset
    elif kind == "cone":
        env.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    elif kind == "solref":
        for g in [env.floor_geom_id, *env.foot_geom_ids]:
            env.model.geom_solref[g] = (val, 1.0)
    elif kind == "integrator":
        env.model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER  # training uses implicitfast
    return env, speed


def episode(env, policy, speed, u, s):
    env.log = []
    o, _ = env.reset(seed=s, options={"desired_goal": np.array([speed, 0, 0, u, u, u], np.float32)})
    x0 = float(env.data.qpos[0]); C, fell = [], False
    for k in range(STEPS):
        o, _, term, trunc, info = env.step(np.asarray(policy(o), np.float32))
        C.append(info["budget_cost"])
        if term:
            fell = True; break
        if trunc:
            break
    C = np.array(C, np.float64)
    return dict(fell=fell, cost=C[100:].mean(axis=0).tolist() if len(C) > 100 else None, speed=(float(env.data.qpos[0]) - x0) / (len(C) * 0.02))


def main():
    arm, seed, cond = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    policy, _ = load_policy(f"{R}/checkpoints/fast_{arm}_20261102_seed{seed}/seed_{seed}/sb3_her_final.pt")
    env, speed = make_env(arm, seed, cond)
    out = dict(arm=arm, seed=seed, cond=cond, spec=CONDS[cond], test_seeds=[SEEDS[0], SEEDS[-1]], results={})
    for u in (1.0, 0.0):
        eps = [episode(env, policy, speed, u, s) for s in SEEDS]
        up = [e for e in eps if not e["fell"]]
        out["results"][f"u{u:g}"] = dict(upright=len(up) / len(eps), cost=np.mean([e["cost"] for e in up], axis=0).tolist() if up else None,
                                         speed=float(np.mean([e["speed"] for e in up])) if up else None)
    env.close()
    os.makedirs(f"{V}/general", exist_ok=True)
    json.dump(out, open(f"{V}/general/{arm}_s{seed}_{cond}.json", "w"))
    r1, r0 = out["results"]["u1"], out["results"]["u0"]
    f = lambda c: "-" if c is None else " ".join(f"{x:.4g}" for x in c)
    print(f"{arm} s{seed} {cond}: u1 up {r1['upright']:.0%} cost {f(r1['cost'])} speed {r1['speed'] or 0:.3f} | u0 up {r0['upright']:.0%} cost {f(r0['cost'])} speed {r0['speed'] or 0:.3f}", flush=True)


if __name__ == "__main__":
    main()
