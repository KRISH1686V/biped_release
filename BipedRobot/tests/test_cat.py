"""token_budget.cat (18 Nov 2026): constraints as terminations (CaT, Chane-Sane et al. 2024) on the window budget, for comparison. The env applies no
reward gate (the bucket still runs); the replay turns each sample's window overdraft c_k = d_k(t+1)/B_k - 1 into delta = max_k p_max clip(c_k^+/c_k^max, 0, 1)
and applies reward - delta max(reward, 0), done <- 1 - (1 - done)(1 - delta), leaving falls alone. CPU; run by path from the workspace root."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from BipedRobot.tests.test_budget_her import BUDGET, fill, make_env, rollout  # noqa: E402

WIN = {**BUDGET, "window_steps": 100, "alive_bonus": 0.2, "overdraft": "soft"}
CAT = {**WIN, "cat": {"p_max_start": 0.05, "p_max_end": 0.25, "tau_c": 0.95}}
ENV_KW = dict(window_steps=100, alive_bonus=0.2, overdraft="soft")


def test_env_never_gates_the_reward_but_still_runs_the_bucket():
    a = make_env(**ENV_KW, cat=CAT["cat"])
    b = make_env(**ENV_KW, rate_min=[10.0, 10.0, 10.0], rate_max=[20.0, 20.0, 20.0])  # a bucket that never overdraws
    goal = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0], np.float32)
    a.reset(seed=3, options={"desired_goal": goal})
    b.reset(seed=3, options={"desired_goal": goal})
    rng = np.random.default_rng(0)
    over = 0
    for _ in range(200):
        act = rng.uniform(-0.8, 0.8, 12).astype(np.float32)
        _, ra, ta, _, ia = a.step(act)
        _, rb, tb, _, _ = b.step(act)
        assert abs(ra - rb) < 1e-6, "CaT's env reward equals that of an env whose bucket never overdraws"
        over += int(ia["budget_overdrawn"])
        if ta or tb:
            break
    assert over > 0, "the tight bucket does overdraw, so the test means something"
    a.close()
    b.close()


def test_replay_applies_delta_to_reward_and_done_as_computed_by_hand():
    env = make_env(**ENV_KW, cat=CAT["cat"])
    data = rollout(env, 1500, amp=0.8)
    rb = fill(env, data, budget=CAT)
    rb0 = fill(env, data, budget={**CAT, "cat": {"p_max_start": 0.0, "p_max_end": 0.0, "tau_c": 0.95}})  # same path, delta = 0
    torch.manual_seed(11)
    obs, _, rew, nxt, done, _ = [x.cpu().numpy() for x in rb.sample()]
    torch.manual_seed(11)
    obs0, _, rew0, _, done0, _ = [x.cpu().numpy() for x in rb0.sample()]
    assert np.array_equal(obs, obs0), "CaT changes only reward and done"
    delta = rb.cat_last_delta.cpu().numpy()
    assert np.allclose(rb0.cat_last_delta.cpu().numpy(), 0.0)
    assert np.allclose(rew, rew0 - delta * np.clip(rew0, 0.0, None), atol=1e-6), "only the positive part of the reward is scaled"
    assert (rew0 < 0).any() and (rew0 > 0).any()
    assert np.allclose(done, 1.0 - (1.0 - done0) * (1.0 - delta), atol=1e-6)
    # delta by hand from the next bucket level the critic sees (level = clip(1 - d/B, -1, 1)), where the level is not clipped
    nl = nxt[:, -3:].astype(np.float64)
    cmax = rb.cat_cmax.cpu().numpy()
    viol = np.clip(-nl, 0.0, None)  # d/B - 1 = -level when the level is above -1
    want = 0.05 * np.max(np.clip(viol / cmax, 0.0, 1.0), axis=1)
    assert all(bool(d["term"]) == bool(d["info"]["fell"]) for d in data), "every termination here is a fall"
    ok = (nl > -1.0 + 1e-6).all(axis=1)
    assert ok.sum() > 100
    falls = done0 > 0.5
    check = ok & ~falls
    assert np.allclose(delta[check], want[check], atol=1e-5), "delta = p_max clip(c+/c_max, 0, 1), max over costs"
    assert (delta[check] > 0).any() and (delta[check] == 0).any(), "both violating and compliant samples are present"
    assert falls.any() and np.allclose(delta[falls], 0.0), "falls keep their reward and done"
    rb.set_cat_progress(1.0)
    assert np.isclose(float(rb.cat_pmax), 0.25)
    rb.set_cat_progress(0.5)
    assert np.isclose(float(rb.cat_pmax), 0.15)
    env.close()


def test_cat_needs_a_window_or_episode_budget_and_is_not_combined_with_lagrange():
    env = make_env(**ENV_KW, cat=CAT["cat"])
    data = rollout(env, 300, amp=0.8)
    with pytest.raises(ValueError):
        fill(env, data, budget={**BUDGET, "cat": CAT["cat"]})  # no window, no episode mode
    with pytest.raises(ValueError):
        fill(env, data, budget={**CAT, "lagrange": {"limit": [0.1, 0.1, 0.1], "lr": 0.0, "init": 0.0}})
    env.close()
