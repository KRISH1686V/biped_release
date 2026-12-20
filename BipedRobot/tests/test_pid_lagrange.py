"""token_budget.lagrange.pid (21 Nov 2026): the PID Lagrangian (Stooke et al. 2020) as OmniSafe's pid_update, per cost on cost / limit, and the
(r - lambda c) / (1 + sum lambda) reward. CPU; run by path from the workspace root."""
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from BipedRobot.tests.test_budget_her import fill, make_env, rollout  # noqa: E402
from BipedRobot.tests.test_comparison_methods import LAGRANGE  # noqa: E402

PID = {"kp": 0.1, "ki": 0.003, "kd": 0.01, "d_delay": 10, "ema_p": 0.95, "ema_d": 0.95, "sum_norm": True}


class OmniSafePID:
    """A line-by-line copy of omnisafe/common/pid_lagrange.py PIDLagrangian.pid_update (sum_norm True, diff_norm False), for one cost."""
    def __init__(self, kp, ki, kd, d_delay, ema_p, ema_d, init, limit):
        self.kp, self.ki, self.kd, self.ap, self.ad, self.limit = kp, ki, kd, ema_p, ema_d, limit
        self.i, self.dp, self.cd, self.cds, self.pen = init, 0.0, 0.0, deque([0.0], maxlen=d_delay), 0.0

    def update(self, j):
        delta = float(j - self.limit)
        self.i = max(0.0, self.i + delta * self.ki)
        self.dp = self.ap * self.dp + (1 - self.ap) * delta
        self.cd = self.ad * self.cd + (1 - self.ad) * float(j)
        d = max(0.0, self.cd - self.cds[0])
        self.pen = max(0.0, self.kp * self.dp + self.i + self.kd * d)
        self.cds.append(self.cd)
        return self.pen


def test_pid_step_equals_omnisafe_on_normalized_costs():
    env = make_env(rate_min=[10.0, 10.0, 10.0], rate_max=[20.0, 20.0, 20.0], p_unconstrained=1.0, alive_bonus=0.2)
    data = rollout(env, 300, amp=0.6)
    cfg = {**LAGRANGE, "lagrange": {**LAGRANGE["lagrange"], "normalize": True, "init": 0.001, "pid": PID}}
    rb = fill(env, data, budget=cfg)
    lim = np.array(cfg["lagrange"]["limit"])
    ref = [OmniSafePID(PID["kp"], PID["ki"], PID["kd"], PID["d_delay"], PID["ema_p"], PID["ema_d"], 0.001, 1.0) for _ in range(3)]
    rng = np.random.default_rng(0)
    for t in range(60):  # costs above, then below the limits, so every term and both clips are exercised
        cost = lim * (rng.uniform(1.2, 3.0, 3) if t < 30 else rng.uniform(0.0, 0.8, 3))
        lam = rb.dual_step(cost)
        want = np.array([r.update(c / l) for r, c, l in zip(ref, cost, lim)])
        assert np.allclose(lam, want, atol=1e-12), t
    assert np.allclose(rb.lam.cpu().numpy(), lam, atol=1e-6)
    assert (lam >= 0).all() and lam.max() > 0
    env.close()


def test_pid_reward_is_lagrangian_reward_over_one_plus_sum_lambda():
    env = make_env(rate_min=[10.0, 10.0, 10.0], rate_max=[20.0, 20.0, 20.0], p_unconstrained=1.0, alive_bonus=0.2)
    data = rollout(env, 1200, amp=0.6)
    base = {**LAGRANGE, "lagrange": {**LAGRANGE["lagrange"], "normalize": True, "lr": 0.0, "init": 0.3}}
    pid = {**LAGRANGE, "lagrange": {**LAGRANGE["lagrange"], "normalize": True, "init": 0.3, "pid": PID}}
    rb_l, rb_p = fill(env, data, budget=base), fill(env, data, budget=pid)
    lam = np.array([0.3, 0.7, 1.9])
    for rb in (rb_l, rb_p):
        rb._lam_np = lam.copy(); rb.lam.copy_(torch.as_tensor(lam, dtype=torch.float32, device=rb.lam.device))
    torch.manual_seed(5)
    _, _, rew_l, _, _, _ = [x.cpu().numpy() for x in rb_l.sample()]
    torch.manual_seed(5)
    _, _, rew_p, _, _, _ = [x.cpu().numpy() for x in rb_p.sample()]
    assert np.allclose(rew_p, rew_l / (1.0 + lam.sum()), atol=1e-5)
    env.close()


def test_default_lagrangian_unchanged_without_pid():
    env = make_env(rate_min=[10.0, 10.0, 10.0], rate_max=[20.0, 20.0, 20.0], p_unconstrained=1.0, alive_bonus=0.2)
    data = rollout(env, 300, amp=0.6)
    rb = fill(env, data, budget=LAGRANGE)
    lim = np.array(LAGRANGE["lagrange"]["limit"])
    lam = rb.dual_step(lim * 1.5)
    assert np.allclose(lam, np.clip(0.0 + 0.1 * 0.5, 0.0, 100.0)), "integral-only dual ascent as before"
    env.close()
