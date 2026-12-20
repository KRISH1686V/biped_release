"""run_policy.py --heading-input (26 Nov 2026): the policy's heading input can be held at 0 for hang and supported runs, where the harness or a hand turns
the robot, and is summed from the gyro in the free ground walk. Uses the exported robot pick (a heading policy) and a pre-heading policy."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
HW = ROOT / "robot_runner"
PICK = ROOT / "robot_runner/policies/policy_r18bGcaps_s11.npz"
sys.path.insert(0, str(HW))
import run_policy as rp  # noqa: E402


def drive(core, steps=100, yaw_rate=0.5):
    """Feed the policy a standing robot that turns at yaw_rate rad/s; return the heading input it saw at each step."""
    core.reset()
    i = 9 + 42 * core.history + (2 if core.clock_hz else 0) + 1
    seen = []
    for _ in range(steps):
        core.step(core.default.astype(np.float32), np.zeros(12, np.float32), np.array([0, 0, yaw_rate], np.float32), np.array([0, 0, -1], np.float32),
                  np.array([0.1, 0, 0], np.float32), np.ones(3, np.float32))
        seen.append(float(core.last_obs[i]))
    return np.array(seen)


@pytest.fixture(scope="module")
def core():
    if not PICK.exists():
        pytest.skip("robot pick export not present")
    c = rp.PolicyCore(str(PICK))
    assert c.heading_scale > 0
    return c


def test_summed_by_default(core):
    core.heading_frozen = False
    h = drive(core)
    # 100 steps at 0.5 rad/s for 0.02 s each = 1 rad, times scale, clipped
    assert h[-1] == pytest.approx(min(core.heading_scale * 1.0, core.heading_clip), abs=1e-4)
    assert np.all(np.diff(h) >= 0)


def test_held_at_zero_when_frozen(core):
    core.heading_frozen = True
    try:
        h = drive(core)
        assert np.all(h == 0.0)
        assert core.heading == 0.0
    finally:
        core.heading_frozen = False


def test_frozen_survives_reset_and_other_inputs_unchanged(core):
    """Holding the heading changes only that input: on the first step after a reset (before the policy's own previous action feeds back, which then
    differs because its input differed) everything else the policy sees is the same as when it is summed."""
    core.heading_frozen = False
    drive(core, steps=1)
    a = core.last_obs.copy()
    core.heading_frozen = True
    try:
        drive(core, steps=1)
        b = core.last_obs.copy()
        assert core.heading_frozen
    finally:
        core.heading_frozen = False
    i = 9 + 42 * core.history + (2 if core.clock_hz else 0) + 1
    diff = np.flatnonzero(a != b)
    assert set(diff.tolist()) == {i}


@pytest.mark.parametrize("stage,choice,frozen", [("hang", "auto", True), ("supported", "auto", True), ("ground", "auto", False),
                                                 ("ground", "zero", True), ("hang", "sum", False), ("supported", "sum", False)])
def test_auto_choice_by_stage(stage, choice, frozen):
    assert rp.heading_input_frozen(stage, choice) is frozen


def test_option_is_parsed():
    with pytest.raises(SystemExit) as e:
        rp.main(["x.npz", "--heading-input", "sideways"])
    assert e.value.code == 2  # argparse rejects a value outside auto, sum, zero


def test_policies_without_heading_ignore_it():
    old = Path(__file__).resolve().parent / "fixtures/policy_7m_s4.npz"
    if not old.exists():
        pytest.skip("old policy not present")
    c = rp.PolicyCore(str(old))
    assert c.heading_scale == 0.0
    c.heading_frozen = True
    a, _ = c.step(c.default.astype(np.float32), np.zeros(12, np.float32), np.array([0, 0, 0.5], np.float32), np.array([0, 0, -1], np.float32),
                  np.array([0.1, 0, 0], np.float32), np.ones(3, np.float32))
    assert np.all(np.isfinite(a))
