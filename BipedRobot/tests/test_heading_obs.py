"""validity.heading_obs (23 Nov 2026): the heading-change input after the slow yaw rate. It must equal the sensed yaw rate summed over the
control steps (times scale, clipped), reset with the walk, change sign under mirroring, and come out identically in run_policy.PolicyCore."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
HW = ROOT / "robot_runner"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HW))
RESOLVED = ROOT / "BipedRobot/runs/fast_deploylong7mr18b_20261102_seed11/seed_11/resolved_config.yaml"
HEADING = {"scale": 2.0, "clip": 1.5}


def heading_resolved(tmp):
    """The hardware policy's resolved config with validity.heading_obs added, written where load_env_config can read it."""
    raw = yaml.safe_load(open(RESOLVED))
    raw["resolved_env_config"]["validity"]["heading_obs"] = dict(HEADING)
    out = Path(tmp) / "resolved_config.yaml"
    out.write_text(yaml.safe_dump(raw))
    return out


def make_env(path):
    from BipedRobot.evaluation_suite_v2 import load_env_config
    from BipedRobot.fast.collector import env_class
    cfg = load_env_config(path)
    return env_class(cfg)(config=cfg, render_mode=None)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    if not RESOLVED.exists():
        pytest.skip("hardware policy run folder not present")
    d = tmp_path_factory.mktemp("heading")
    return d, heading_resolved(d)


def test_off_by_default():
    if not RESOLVED.exists():
        pytest.skip("hardware policy run folder not present")
    e = make_env(RESOLVED)
    assert e.heading_scale == 0.0
    obs, _ = e.reset(seed=1)
    assert obs["observation"].shape[0] == e.observation_space.spaces["observation"].shape[0]


def test_input_is_the_summed_sensed_yaw_rate(setup):
    _, path = setup
    e, base = make_env(path), make_env(RESOLVED)
    assert e.observation_space.spaces["observation"].shape[0] == base.observation_space.spaces["observation"].shape[0] + 1
    n, h, g = e.num_joints, e.history, e.obs_scale["base_ang_vel"]
    rng = np.random.default_rng(0)
    for episode in range(2):  # the sum restarts with every walk
        obs, _ = e.reset(seed=5 + episode)
        total = 0.0
        for k in range(150):
            o = obs["observation"]
            total += float(o[42 * (h - 1) + 2 * n + 2]) / g * e.dt  # newest frame's sensed yaw rate
            want = float(np.clip(HEADING["scale"] * total, -HEADING["clip"], HEADING["clip"]))
            assert o[42 * h + 3] == pytest.approx(want, abs=1e-5), f"episode {episode} step {k}"
            obs, _, term, trunc, _ = e.step(rng.uniform(-0.1, 0.1, 12).astype(np.float32))
            if term or trunc:
                break
        assert k > 60


def test_mirror_flips_it():
    from BipedRobot.fast.mirror import obs_maps
    p1, s1 = obs_maps(5, 3, True, True)
    p2, s2 = obs_maps(5, 3, True, 2)
    assert len(p2) == len(p1) + 1
    i = 6 + 3 + 42 * 5 + 2  # slow yaw rate, then the heading input
    assert s2[i] == -1.0 and s2[i + 1] == -1.0 and p2[i + 1] == i + 1
    assert np.array_equal(p1[:i + 1], p2[:i + 1]) and np.array_equal(s1[:i + 1], s2[:i + 1])


def test_runner_matches_training_env(setup):
    """Export a small random policy with the heading input, drive the env with random actions, hand the runner each step's sensed gyro."""
    import export_policy
    from run_policy import PolicyCore
    d, path = setup
    e = make_env(path)
    obs_dim, hid = 3 + 6 + 42 * e.history + 2 + 1 + 1 + 3, 32
    keep = torch.arange(3, obs_dim - 3)
    gen = torch.Generator().manual_seed(0)
    actor = {"keep": keep, "latent_pi.0.weight": 0.1 * torch.randn(hid, len(keep), generator=gen), "latent_pi.0.bias": torch.zeros(hid),
             "latent_pi.2.weight": 0.1 * torch.randn(hid, hid, generator=gen), "latent_pi.2.bias": torch.zeros(hid),
             "mu.weight": 0.1 * torch.randn(12, hid, generator=gen), "mu.bias": torch.zeros(12)}
    torch.save({"actor": actor, "obs_dim": obs_dim, "steps": 0}, d / "fake.pt")
    export_policy.main([str(d / "fake.pt"), str(path), str(d / "p.npz")])
    z = np.load(d / "p.npz")
    assert float(z["heading_scale"]) == HEADING["scale"] and float(z["heading_clip"]) == HEADING["clip"]
    core = PolicyCore(str(d / "p.npz"))
    obs, _ = e.reset(seed=3)
    n, g = e.num_joints, e.obs_scale["base_ang_vel"]
    rng = np.random.default_rng(1)
    zeros = np.zeros(12, np.float32)
    for k in range(150):
        o = obs["observation"]
        gyro = o[42 * (e.history - 1) + 2 * n:42 * (e.history - 1) + 2 * n + 3] / g
        core.step(core.default.astype(np.float32), zeros, gyro, np.array([0, 0, -1], np.float32), np.array([0.1, 0, 0], np.float32), np.ones(3, np.float32))
        i = 9 + 42 * e.history + 2
        assert core.last_obs[i] == pytest.approx(float(o[42 * e.history + 2]), abs=1e-5), f"slow yaw, step {k}"
        assert core.last_obs[i + 1] == pytest.approx(float(o[42 * e.history + 3]), abs=1e-5), f"heading, step {k}"
        obs, _, term, trunc, _ = e.step(rng.uniform(-0.1, 0.1, 12).astype(np.float32))
        if term or trunc:
            break
    assert k > 60 and abs(core.last_obs[i + 1]) > 0.0


def test_policies_without_it_unchanged():
    from run_policy import PolicyCore
    core = PolicyCore(str(Path(__file__).resolve().parent / "fixtures/policy_7m_s4.npz"))
    assert core.heading_scale == 0.0
    core.step(core.default.astype(np.float32), np.zeros(12, np.float32), np.array([0, 0, 0.5], np.float32), np.array([0, 0, -1], np.float32),
              np.array([0.2, 0, 0], np.float32), np.ones(3, np.float32))
    assert core.heading == 0.0 and core.last_obs.shape == (core.obs_dim,)
