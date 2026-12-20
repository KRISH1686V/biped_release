"""lagrange.conditioned (15 Nov 2026): the limit-conditioned Lagrangian. Budgets are drawn, shown and relabeled as for the method, no bucket acts, and every
sample pays lambda(u) x cost / r(u) with lambda piecewise linear in u. Run by path from the workspace root."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from BipedRobot.fast.budget_env import decode_rate  # noqa: E402
from BipedRobot.fast.budget_replay import BudgetHerReplay  # noqa: E402
from BipedRobot.fast.replay import RewardConfig  # noqa: E402
from BipedRobot.tests.test_budget_her import BUDGET, DEVICE, env_obs_dim, fill, make_env, relabeled_truth, rollout  # noqa: E402

LAG = {"conditioned": True, "bins": 6, "lr": 0.1, "every": 1000, "init": 0.0, "max": 10.0, "normalize": True}
COND = {**BUDGET, "alive_bonus": 0.2, "overdraft": "soft", "u_low": -0.25, "lagrange": LAG}
ENV_KW = dict(alive_bonus=0.2, overdraft="soft", u_low=-0.25, lagrange=LAG)
TABLE = np.array([[3.0, 2.0, 1.0], [2.0, 1.5, 0.5], [1.0, 1.0, 0.25], [0.5, 0.5, 0.1], [0.2, 0.1, 0.05], [0.0, 0.0, 0.0]])


def key(o):
    return np.concatenate((o[:3], o[9:-3])).tobytes()


def set_table(rb, t):
    rb._lam_tab_np = np.array(t, dtype=np.float64)
    rb.lam_tab.copy_(torch.as_tensor(rb._lam_tab_np, dtype=torch.float32, device=DEVICE))


def test_env_has_no_bucket_levels_full_and_reward_never_gated():
    env = make_env(**ENV_KW)
    assert env.no_bucket
    data = rollout(env, 800, amp=0.6)
    over = 0
    for d in data:
        assert np.allclose(d["obs"][-3:], 1.0) and np.allclose(d["nxt"][-3:], 1.0)
        over += int(d["info"]["budget_overdrawn"])
        if not d["info"]["fell"]:
            goal = d["obs"][3:6].astype(np.float32)
            base = float(env.compute_reward(d["nxt"][:3], goal, d["info"]))
            assert abs(d["r"] - (base + env.alive_bonus)) < 1e-5
    assert over > 0, "the rollout must overdraw the (inactive) bucket, or the test proves nothing"
    env.close()


def test_default_env_still_gates_the_reward():
    env = make_env(alive_bonus=0.2, overdraft="soft", u_low=-0.25)
    assert not env.no_bucket
    data = rollout(env, 800, amp=0.6)
    assert any(not np.allclose(d["obs"][-3:], 1.0) for d in data)
    env.close()


def test_lambda_is_piecewise_linear_in_u_and_clamped():
    env = make_env(**ENV_KW)
    rb = BudgetHerReplay(1000, 1, 64, 2, env_obs_dim(env), 12, RewardConfig.from_env(env), DEVICE, COND)
    assert rb.conditioned and rb.lam_tab.shape == (6, 3)
    set_table(rb, TABLE)
    centres = -0.25 + 0.25 * np.arange(6)
    for j, c in enumerate(centres):
        assert np.allclose(rb.lam_at_np(np.full((1, 3), c)), TABLE[j])
    mid = 0.5 * (centres[1] + centres[2])
    assert np.allclose(rb.lam_at_np(np.full((1, 3), mid)), 0.5 * (TABLE[1] + TABLE[2]))
    assert np.allclose(rb.lam_at_np(np.full((1, 3), -1.0)), TABLE[0]) and np.allclose(rb.lam_at_np(np.full((1, 3), 2.0)), TABLE[-1])
    u = np.random.default_rng(1).uniform(-0.5, 1.2, (200, 3))
    t = rb.lam_at(torch.as_tensor(u, dtype=torch.float32, device=DEVICE)).cpu().numpy()
    assert np.allclose(t, rb.lam_at_np(u), atol=1e-5)
    env.close()


def test_dual_step_per_bin_rises_falls_and_stays_in_range():
    env = make_env(**ENV_KW)
    rb = BudgetHerReplay(1000, 1, 64, 2, env_obs_dim(env), 12, RewardConfig.from_env(env), DEVICE, COND)
    u = np.full((1, 3), 0.25)  # centre of bin 2
    r = decode_rate(u[0], np.array(BUDGET["rate_min"]), np.array(BUDGET["rate_max"]))
    for _ in range(50):
        rb.dual_accumulate(u, (2.0 * r)[None])
    tab = rb.dual_step_conditioned()
    want = np.zeros((6, 3)); want[2] = 0.1
    assert np.allclose(tab, want), "twice the limit raises only that bin, by the step size"
    for _ in range(50):
        rb.dual_accumulate(u, r[None])
    assert np.allclose(rb.dual_step_conditioned(), want), "at the limit nothing changes"
    for _ in range(30):
        rb.dual_accumulate(u, (0.0 * r)[None])
    assert np.allclose(rb.dual_step_conditioned(), 0.0), "never below zero"
    for _ in range(200):
        for _ in range(30):
            rb.dual_accumulate(u, (1000.0 * r)[None])
        tab = rb.dual_step_conditioned()
    assert np.allclose(tab[2], 10.0) and np.allclose(np.delete(tab, 2, axis=0), 0.0), "capped, and bins with too few steps keep their value"
    for _ in range(10):
        rb.dual_accumulate(u, (1000.0 * r)[None])
    assert np.allclose(rb.dual_step_conditioned(), tab), "fewer than min_weight steps: no update"
    nc = rb.read_ncost()
    assert nc.shape == (3,) and (nc > 0).all()
    env.close()


@pytest.mark.parametrize("w", [0.0, 0.3])
def test_fixed_weight_with_lr_0_never_moves(w):
    """16 Nov 2026: c17K0 (lambda held at 0) and c17wc (weight-conditioned penalty, 0.3 per unit of r(u)) use lr 0 with init = max = w."""
    lag = {**LAG, "lr": 0.0, "init": w, "max": w}
    env = make_env(**{**ENV_KW, "lagrange": lag})
    rb = BudgetHerReplay(1000, 1, 64, 2, env_obs_dim(env), 12, RewardConfig.from_env(env), DEVICE, {**COND, "lagrange": lag})
    for uu in (-0.25, 0.1, 0.5, 1.0):
        u = np.full((1, 3), uu)
        r = decode_rate(u[0], np.array(BUDGET["rate_min"]), np.array(BUDGET["rate_max"]))
        for _ in range(40):
            rb.dual_accumulate(u, (1000.0 * r)[None])
        assert np.allclose(rb.dual_step_conditioned(), w), "far over the limit: no change with lr 0"
        for _ in range(40):
            rb.dual_accumulate(u, (0.0 * r)[None])
        assert np.allclose(rb.dual_step_conditioned(), w), "far under the limit: no change with lr 0"
        assert np.allclose(rb.lam_at_np(u), w) and np.allclose(rb.lam_at(torch.as_tensor(u, dtype=torch.float32, device=DEVICE)).cpu().numpy(), w)
    env.close()


def test_every_sample_pays_lambda_of_its_own_budget_and_levels_stay_full():
    env = make_env(**ENV_KW)
    data = rollout(env, 1500, amp=0.6)
    rb, rb0 = fill(env, data, budget=COND), fill(env, data, budget=COND)
    set_table(rb, TABLE)
    torch.manual_seed(7)
    obs, _, rew, nxt, _, _ = [x.cpu().numpy() for x in rb.sample()]
    torch.manual_seed(7)
    obs0, _, rew0, _, _, _ = [x.cpu().numpy() for x in rb0.sample()]
    assert np.array_equal(obs, obs0), "only the reward depends on lambda"
    assert np.allclose(obs[:, -3:], 1.0) and np.allclose(nxt[:, -3:], 1.0)
    stored = {key(d["obs"]): d for d in data}
    index = relabeled_truth(env, rb, data)
    relabeled = 0
    for j in range(len(rew)):
        d = stored[key(obs[j])]
        u = obs[j, 6:9].astype(np.float64)
        rate = decode_rate(u, env.rate_min, env.rate_max)
        pen = float((rb.lam_at_np(u[None])[0] * d["info"]["budget_cost"] / rate).sum())
        assert abs((rew0[j] - pen) - rew[j]) < 1e-3 * max(1.0, abs(pen))
        if j < rb.nb_virtual:  # relabeled: base reward at the new goal plus the alive bonus, never gated by a bucket
            relabeled += int(not np.allclose(u, d["obs"][6:9]))
            base = float(env.compute_reward(d["nxt"][:3], obs[j, 3:6].astype(np.float32), d["info"]))
            want = base if d["info"]["fell"] else base + env.alive_bonus
            assert abs(want - rew0[j]) < 1e-4
        else:
            assert np.array_equal(obs[j, 6:9], d["obs"][6:9]), "real samples keep their stored budget"
    assert relabeled > 50, "budgets are relabeled as for the method"
    env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_graph_capture_sees_the_table_change():
    env = make_env(**ENV_KW)
    data = rollout(env, 1200, amp=0.6)
    rb = fill(env, data, batch=256, budget=COND)
    B = rb.batch_size
    o_s, r_s = torch.zeros((B, rb.obs_dim), device=DEVICE), torch.zeros(B, device=DEVICE)
    rb.sample()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        o, _, r, _, _, _ = rb.sample()
        o_s.copy_(o)
        r_s.copy_(r)
    stored = {key(d["obs"]): d for d in data}
    for scale in (0.0, 1.0):
        set_table(rb, TABLE * scale)
        g.replay()
        torch.cuda.synchronize()
        obs, rew = o_s.cpu().numpy(), r_s.cpu().numpy()
        for j in range(rb.nb_virtual, B):  # real transitions keep their stored reward, then pay lambda(u) x cost / r(u)
            d = stored[key(obs[j])]
            u = obs[j, 6:9].astype(np.float64)
            pen = float((rb.lam_at_np(u[None])[0] * d["info"]["budget_cost"] / decode_rate(u, env.rate_min, env.rate_max)).sum())
            assert abs(rew[j] - (d["r"] - pen)) < 1e-3 * max(1.0, abs(pen))
    env.close()
