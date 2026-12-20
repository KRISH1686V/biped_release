"""token_budget.straight_ungated (24 Nov 2026): shaping.straight's paid reward (info r_straight) is exempt from the reward gate, in the env and in
relabeled samples, for the soft and the hard gate; checked against brute force. Run by path from the workspace root."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from BipedRobot.fast.budget_env import BudgetLocoEnv, decode_rate  # noqa: E402
from BipedRobot.fast.budget_replay import BudgetHerReplay  # noqa: E402
from BipedRobot.fast.replay import RewardConfig  # noqa: E402
from BipedRobot.tests.test_budget_her import BUDGET, DEVICE, env_config, env_obs_dim, relabeled_truth, rollout  # noqa: E402
from BipedRobot.tests.test_budget_window import brute_window  # noqa: E402

W = 20
STRAIGHT = {"weight": 1.0, "yaw_std": 0.10, "y_std": 0.05}


def make(gate):
    ec = env_config(window_steps=W, alive_bonus=0.2, straight_ungated=True, overdraft=gate)
    ec.setdefault("shaping", {})["smooth_penalties"] = True
    ec["shaping"]["straight"] = dict(STRAIGHT)
    env = BudgetLocoEnv(config=ec)
    env.reward_mode = "track"
    return env, {**BUDGET, "window_steps": W, "alive_bonus": 0.2, "straight_ungated": True, "overdraft": gate}


def gated(base, s, over, factor, gate, alive):
    if gate == "soft":
        return min(base - s, (base - s) * factor) + s + alive
    return (s if over else base) + alive


@pytest.mark.parametrize("gate", ["soft", "hard"])
def test_env_pays_straight_outside_the_gate(gate):
    env, _ = make(gate)
    assert env.straight_ungated and env.straight_weight == 1.0
    data = rollout(env, 900, amp=0.6)
    ep, over_seen, checked = [], 0, 0
    for d in data:
        ep.append(d)
        if d["term"] or d["trunc"]:
            goal = ep[0]["obs"][3:9].astype(np.float64)
            rate = decode_rate(goal[3:], env.rate_min, env.rate_max); cap = rate * env.burst_steps
            deficits = brute_window(np.array([e["info"]["budget_cost"] for e in ep], dtype=np.float64), rate, W)
            for t, e in enumerate(ep):
                if e["info"]["fell"]:
                    continue
                s = e["info"]["r_straight"]
                base = float(env.compute_reward(e["nxt"][:3], goal[:3].astype(np.float32), e["info"]))
                over = bool((deficits[t + 1] > cap).any())
                factor = float(np.exp(-(np.maximum(0.0, deficits[t + 1] - cap) / cap).sum()))
                assert abs(gated(base, s, over, factor, gate, 0.2) - e["r"]) < 1e-4, (t, base, s, over, e["r"])
                over_seen += int(over); checked += 1
            ep = []
    assert checked > 300 and over_seen > 10, "the test must cover overdrawn steps"
    env.close()


@pytest.mark.parametrize("gate", ["soft", "hard"])
def test_relabeling_pays_straight_outside_the_gate(gate):
    env, budget = make(gate)
    data = rollout(env, 1500, amp=0.6)
    rb = BudgetHerReplay(4000, 1, 512, 2, env_obs_dim(env), 12, RewardConfig.from_env(env), DEVICE, budget)
    assert rb.N_SCALARS == 7 + 3 + 1 and rb.i_straight == rb.i_rew + 10
    i = rb.i_rew
    for d in data:
        row = np.zeros((1, rb.width), dtype=np.float32); info = d["info"]
        row[0, :rb.obs_dim], row[0, rb.i_next:rb.i_act], row[0, rb.i_act:i] = d["obs"], d["nxt"], d["a"]
        row[0, i:i + 11] = (d["r"], d["term"], info["r_smooth"], info["r_gait_move"], info["r_gait_still"], info["r_flight"], info["fell"],
                            *info["budget_cost"], info["r_straight"])
        rb.add(torch.as_tensor(row, device=DEVICE), np.array([d["term"] or d["trunc"]]))
    index = relabeled_truth(env, rb, data)
    checked = over = 0
    for _ in range(4):
        obs, _, rew, nxt, _, _ = rb.sample()
        obs, rew = obs.cpu().numpy(), rew.cpu().numpy()
        for j in range(rb.nb_virtual):
            ep, t = index[np.concatenate((obs[j, :3], obs[j, 9:-3])).tobytes()]
            goal = obs[j, 3:9].astype(np.float64)
            rate = decode_rate(goal[3:], env.rate_min, env.rate_max); cap = rate * env.burst_steps
            deficits = brute_window(np.array([e["info"]["budget_cost"] for e in ep], dtype=np.float64), rate, W)
            e = ep[t]
            base = float(env.compute_reward(e["nxt"][:3], goal[:3].astype(np.float32), e["info"]))
            is_over = bool((deficits[t + 1] > cap).any())
            factor = float(np.exp(-(np.maximum(0.0, deficits[t + 1] - cap) / cap).sum()))
            want = base if e["info"]["fell"] else gated(base, e["info"]["r_straight"], is_over, factor, gate, 0.2)
            assert abs(want - rew[j]) < 1e-4, (want, rew[j], is_over)
            checked += 1; over += int(is_over)
    assert checked > 1000 and over > 10, "the test must cover overdrawn relabels"
    env.close()


def test_off_by_default_keeps_the_row_layout():
    env, _ = make("soft")
    rb = BudgetHerReplay(400, 1, 64, 2, env_obs_dim(env), 12, RewardConfig.from_env(env), DEVICE, {**BUDGET, "window_steps": W})
    assert not rb.straight_ungated and rb.i_straight is None and rb.N_SCALARS == 10
    env.close()
