"""Warm start (--init_from, 28 Nov 2026): SacLearner.load_init copies the saved actor into the actor and the EMA actor and the saved critic into the
critic and the target critic, exactly and in place, and refuses to load after the first update. Run by path from the workspace root."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from BipedRobot.fast.learner import SacLearner  # noqa: E402

OBS, ACT, PRIV = 30, 12, 4
KEEP = list(range(3, 27))


def learner(seed):
    torch.manual_seed(seed)
    return SacLearner(None, OBS, ACT, torch.device("cpu"), layer_norm=True, avg_q=True, ema_tau=0.002, priv_dim=PRIV, actor_keep=KEEP)


def saved_state(src):
    """As train.py's save(): the EMA actor under 'actor', the critic under 'critic'."""
    with torch.no_grad():
        for p in list(src.actor_ema.parameters()) + list(src.critic.parameters()):
            p.add_(torch.randn_like(p))
    return {"actor": src.actor_ema.state_dict(), "critic": src.critic.state_dict(), "obs_dim": OBS, "act_dim": ACT, "priv_dim": PRIV, "steps": 1}


def same(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def test_load_init_copies_exactly_and_in_place():
    src, dst = learner(0), learner(1)
    state = saved_state(src)
    assert not same(dst.actor, src.actor_ema) and not same(dst.critic, src.critic)
    tensors = [id(p) for p in dst._a + dst._e + dst._p + dst._t]
    dst.load_init(state)
    assert [id(p) for p in dst._a + dst._e + dst._p + dst._t] == tensors, "the update lists must still point at the live parameters"
    assert same(dst.actor, src.actor_ema) and same(dst.actor_ema, src.actor_ema)
    assert same(dst.critic, src.critic) and same(dst.critic_target, src.critic)
    assert torch.equal(dst.actor.keep, torch.as_tensor(KEEP))


def test_load_init_rejects_a_different_network():
    src = SacLearner(None, OBS + 1, ACT, torch.device("cpu"), layer_norm=True, avg_q=True, ema_tau=0.002, priv_dim=PRIV, actor_keep=KEEP)
    with pytest.raises(RuntimeError):
        learner(1).load_init({"actor": src.actor_ema.state_dict(), "critic": src.critic.state_dict()})


def test_load_init_must_come_before_the_first_update():
    dst = learner(1)
    dst._graph = object()  # stands in for a captured graph
    with pytest.raises(RuntimeError, match="before the first update"):
        dst.load_init(saved_state(learner(0)))
