"""Fine-tuning anchor (--anchor, 28 Nov 2026): with anchor > 0 the actor loss gains anchor * |mu(s) - mu_0(s)|^2, mu_0 the frozen warm-start actor
copied by load_init. Off by default (no change to the learner's state or stats); needs a warm start; the copy is exact, frozen and separate; the
logged drift is the mean squared distance; and a strong anchor keeps the actor nearer mu_0 than no anchor. Run by path from the workspace root."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from BipedRobot.fast.learner import SacLearner  # noqa: E402

OBS, ACT, PRIV, B = 30, 12, 4, 64
KEEP = list(range(3, 27))


class FakeReplay:
    """Fixed random batches with the shapes of GpuHerReplay.sample (asymmetric critic: eight tensors)."""
    act_dim = ACT

    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        r = lambda *s: torch.randn(*s, generator=g)
        self.batch = (r(B, OBS), r(B, ACT).clamp(-1, 1), r(B), r(B, OBS), torch.zeros(B), torch.full((B,), 0.99), r(B, PRIV), r(B, PRIV))

    def sample(self):
        return self.batch


def learner(seed, anchor=0.0, replay=None):
    torch.manual_seed(seed)
    return SacLearner(replay, OBS, ACT, torch.device("cpu"), layer_norm=True, avg_q=True, ema_tau=0.002, priv_dim=PRIV, actor_keep=KEEP,
                      caps_t=0.03, caps_s=0.14, anchor=anchor)


def saved_state(src):
    return {"actor": src.actor_ema.state_dict(), "critic": src.critic.state_dict(), "obs_dim": OBS, "act_dim": ACT, "priv_dim": PRIV, "steps": 1}


def same(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def test_off_by_default():
    lr = learner(0, replay=FakeReplay())
    assert lr.anchor == 0.0 and lr.actor_anchor is None and lr.stats.numel() == 5
    lr.load_init(saved_state(learner(1)))
    assert lr.actor_anchor is None
    lr.update()
    assert "anchor_drift" not in lr.read_stats()


def test_anchor_needs_a_warm_start():
    with pytest.raises(RuntimeError, match="needs load_init"):
        learner(0, anchor=1.0, replay=FakeReplay()).update()


def test_anchor_copy_is_exact_frozen_and_separate():
    src, dst = learner(0), learner(1, anchor=1.0, replay=FakeReplay())
    dst.load_init(saved_state(src))
    assert same(dst.actor_anchor, src.actor_ema) and same(dst.actor_anchor, dst.actor)
    assert all(not p.requires_grad for p in dst.actor_anchor.parameters())
    assert not {id(p) for p in dst.actor_anchor.parameters()} & {id(p) for p in dst.actor.parameters()}
    before = {k: v.clone() for k, v in dst.actor_anchor.state_dict().items()}
    for _ in range(5):
        dst.update()
    assert all(torch.equal(before[k], v) for k, v in dst.actor_anchor.state_dict().items()), "the anchor must not train"
    assert not same(dst.actor, dst.actor_anchor), "the actor must still train"


def test_logged_drift_is_the_mean_squared_distance():
    dst = learner(1, anchor=1.0, replay=FakeReplay())
    dst.load_init(saved_state(learner(0)))
    obs = dst.replay.batch[0]
    with torch.no_grad():
        for p in dst.actor.parameters():
            p.add_(0.05 * torch.randn_like(p))
        want = (dst.actor.deterministic(obs) - dst.actor_anchor.deterministic(obs)).pow(2).sum(-1).mean()
        got = dst._anchor_loss(obs)
    assert want > 0 and torch.allclose(got, 1.0 * want) and torch.allclose(dst._drift, want)
    dst.update()
    assert dst.read_stats()["anchor_drift"] > 0


def test_strong_anchor_stays_nearer():
    state = saved_state(learner(0))
    drift = {}
    for w in (0.0, 100.0):
        lr = learner(1, anchor=w, replay=FakeReplay(3))
        lr.load_init(state)
        ref = learner(1)
        ref.load_init(state)
        for _ in range(40):
            lr.update()
        obs = lr.replay.batch[0]
        with torch.no_grad():
            drift[w] = float((lr.actor.deterministic(obs) - ref.actor.deterministic(obs)).pow(2).sum(-1).mean())
    assert drift[100.0] < 0.5 * drift[0.0], drift


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_anchor_runs_in_a_cuda_graph():
    """Regression (28 Nov 2026): the logged drift once kept its autograd graph, and freeing it during capture broke the CUDA graph."""
    dev = torch.device("cuda")
    batch = tuple(t.to(dev) for t in FakeReplay(5).batch)

    class GpuReplay:
        act_dim = ACT

        def sample(self):
            return batch
    torch.manual_seed(0)
    src = SacLearner(None, OBS, ACT, dev, mode="graph", layer_norm=True, avg_q=True, ema_tau=0.002, priv_dim=PRIV, actor_keep=KEEP)
    lr = SacLearner(GpuReplay(), OBS, ACT, dev, mode="graph", layer_norm=True, avg_q=True, ema_tau=0.002, priv_dim=PRIV, actor_keep=KEEP,
                    caps_t=0.03, caps_s=0.14, anchor=10.0)
    lr.load_init({"actor": src.actor_ema.state_dict(), "critic": src.critic.state_dict()})
    for _ in range(3):
        lr.update()
    torch.cuda.synchronize()
    assert lr.read_stats()["anchor_drift"] > 0
