"""token_budget cost "power", added 13 Nov 2026: mean over the joints of |actuator torque x joint velocity| at the end of the control step. CPU only."""
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from BipedRobot.fast.collector import env_class  # noqa: E402
from BipedRobot.train_her_biped import build_env_config  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
NEW = REPO / "config/v2_deploy_budget_alpha30_r19p_fit.yaml"
OLD = REPO / "config/v2_deploy_budget_alpha30_r17wS_fit.yaml"


def make(path=NEW):
    c = yaml.safe_load(path.read_text())
    ec = build_env_config(c, "medium", False)
    for k in ("validity", "token_budget"):
        if k in c:
            ec[k] = c[k]
    return env_class(ec)(config=ec, render_mode=None)


def test_config_names_power_and_keeps_three_costs():
    env = make()
    assert env.cost_names == ("power", "slip", "jshake") and env.n_cost == 3
    assert env.observation_space["desired_goal"].shape == (6,)
    env.close()


def test_power_cost_is_mean_abs_torque_times_joint_velocity():
    env = make()
    env.reset(seed=1, options={"desired_goal": np.array([0.1, 0, 0, 1, 1, 1], np.float32)})
    rng = np.random.default_rng(0)
    seen = []
    for k in range(12):
        _, _, term, trunc, info = env.step(rng.uniform(-0.3, 0.3, 12).astype(np.float32))
        want = float(np.mean(np.abs(env.data.actuator_force[env.actuator_ids] * env.data.qvel[env.joint_dof_adrs])))
        if k >= env.settle_steps:  # settle_steps zeroes every cost on the first control steps
            assert info["budget_cost"][0] == pytest.approx(want, rel=1e-5, abs=1e-8)
            seen.append(want)
        else:
            assert info["budget_cost"][0] == 0.0
        if term or trunc:
            break
    assert seen and max(seen) > 0.0
    env.close()


def test_only_configs_that_name_power_change():
    a, b = make(OLD), make(OLD)
    g = np.array([0.1, 0, 0, 0.5, 0.5, 0.5], np.float32)
    a.reset(seed=3, options={"desired_goal": g}); b.reset(seed=3, options={"desired_goal": g})
    assert a.cost_names == ("flight", "slip", "jshake")
    for _ in range(10):
        act = np.full(12, 0.1, np.float32)
        ra, rb = a.step(act), b.step(act)
        assert ra[1] == rb[1] and np.array_equal(ra[4]["budget_cost"], rb[4]["budget_cost"])
    a.close(); b.close()
