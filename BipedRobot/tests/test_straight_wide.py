"""shaping.straight.wide_yaw_std (26 Nov 2026): a wide heading term mixed into the straight reward's yaw half, so steering back from 15-40 deg off still
pays. Off by default: then straight_match is exactly the old formula. On: it matches the new formula, keeps its maximum of 1, and falls steadily with the
heading error out to 60 deg, where the old term is flat beyond about 15 deg."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RESOLVED = ROOT / "BipedRobot/runs/fast_deploylong7mr18bGcaps_20261102_seed11/seed_11/resolved_config.yaml"


def make_env(tmp, wide=None):
    from BipedRobot.evaluation_suite_v2 import load_env_config
    from BipedRobot.fast.collector import env_class
    raw = yaml.safe_load(open(RESOLVED))
    st = raw["resolved_env_config"]["shaping"]["straight"]
    assert st and "wide_yaw_std" not in st
    if wide is not None:
        st.update(wide)
    path = Path(tmp) / f"rc_{'on' if wide else 'off'}.yaml"
    path.write_text(yaml.safe_dump(raw))
    cfg = load_env_config(path)
    return env_class(cfg)(config=cfg, render_mode=None)


def match_at(env, err, side=0.0):
    """straight_match the env pays for a given heading error and sideways offset (the error function is replaced, the step is real)."""
    env.reset(seed=0)
    env.straight_error = lambda: (err, side)
    _, _, _, _, info = env.step(np.zeros(env.action_space.shape, np.float32))
    return info["straight_match"]


@pytest.fixture(scope="module")
def envs(tmp_path_factory):
    if not RESOLVED.exists():
        pytest.skip("r18bGcaps run folder not present")
    d = tmp_path_factory.mktemp("wide")
    return make_env(d), make_env(d, {"wide_yaw_std": 0.5, "wide_frac": 0.5})


def test_off_is_the_old_formula(envs):
    off, _ = envs
    assert off.straight_wide_std == 0.0
    s, sy = off.straight_yaw_std, off.straight_y_std
    for e, y in ((0.0, 0.0), (0.2, 0.03), (0.4, -0.1), (-1.0, 0.0)):
        assert match_at(off, e, y) == pytest.approx(0.5 * np.exp(-(e / s) ** 2) + 0.5 * np.exp(-(y / sy) ** 2), abs=1e-7)


def test_on_is_the_new_formula_with_the_same_maximum(envs):
    _, on = envs
    s, sy = on.straight_yaw_std, on.straight_y_std
    assert match_at(on, 0.0, 0.0) == pytest.approx(1.0)
    for e, y in ((0.2, 0.03), (0.4, -0.1), (-1.0, 0.0)):
        want = 0.5 * (0.5 * np.exp(-(e / s) ** 2) + 0.5 * np.exp(-(e / 0.5) ** 2)) + 0.5 * np.exp(-(y / sy) ** 2)
        assert match_at(on, e, y) == pytest.approx(want, abs=1e-7)


def test_on_still_pays_for_steering_back_past_15_deg(envs):
    off, on = envs
    errs = np.radians([15, 20, 30, 40, 60])
    m_on = [match_at(on, e) for e in errs]
    m_off = [match_at(off, e) for e in errs]
    assert all(a > b for a, b in zip(m_on, m_on[1:]))  # falls steadily with the error
    assert m_off[1] - m_off[3] < 0.01  # the old term: 20 and 40 deg pay the same within 0.01
    assert m_on[1] - m_on[3] > 0.1     # the new term: coming back from 40 to 20 deg is worth more than 0.1
