"""run_policy.py --budget-switch (16 Nov 2026): the knob turned mid-walk. The policy gets the new u from the set control step on, nothing else changes.
Stand-in robot and policy, so no biped_ws and no servos are needed. Run by path from the workspace root."""
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO.parent / "robot_runner"
sys.path.insert(0, str(TOOLS))
import run_policy as rp  # noqa: E402

PY = sys.executable


class Core:
    default = np.zeros(12, np.float32)

    def __init__(self):
        self.seen = []

    def reset(self):
        pass

    def step(self, q, qd, gyro, gravity, command, u, ramp, **kw):
        self.seen.append(np.array(u, np.float32))
        return np.zeros(12, np.float32), self.default.copy()


class Robot:
    volts, temp, missed, joints, last_imu = 12.0, 30.0, [0], [], None

    def read_joints(self):
        return np.zeros(12, np.float32)

    def read_imu(self):
        return np.zeros(3, np.float32), np.array([0.0, 0.0, -1.0], np.float32)

    def write(self, target):
        pass


class Clock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep_until(self, t):
        self.t = max(self.t, t)


def run(u_switch=None, seconds=1.0):
    core, u = Core(), np.ones(3, np.float32)
    rp.control_loop(core, Robot(), [0.1, 0.0, 0.0], u, seconds, 1.0, 0.0, lambda s: None, clock=Clock(), u_switch=u_switch)
    assert np.array_equal(u, np.ones(3)), "the caller's budget is left alone"
    return np.array(core.seen)


def test_no_switch_keeps_the_budget():
    seen = run()
    assert len(seen) == 50 and np.all(seen == 1.0)


def test_switch_changes_the_budget_from_the_set_step_on():
    seen = run((20, np.array([0.0, 0.5, 0.25], np.float32)))
    assert len(seen) == 50
    assert np.all(seen[:20] == 1.0)
    assert np.allclose(seen[20:], [0.0, 0.5, 0.25])


def test_bad_switch_values_stop_before_anything_else():
    for bad in ("10:0,0", "0:0,0,0", "999:0,0,0", "10:0,0,2", "ten:0,0,0", "10-0,0,0"):
        r = subprocess.run([PY, str(TOOLS / "run_policy.py"), "no_such_policy.npz", "--stage", "hang", "--budget-switch", bad], capture_output=True, text=True, timeout=120)
        assert r.returncode != 0 and "--budget-switch needs SECONDS:u1,u2,u3" in r.stderr, (bad, r.stderr[-300:])


def test_bad_turn_values_stop_before_anything_else():
    """17 Nov 2026: --turn, the yaw-rate command, is limited to 0.3 rad/s either way."""
    for bad in ("0.5", "-0.31"):
        r = subprocess.run([PY, str(TOOLS / "run_policy.py"), "no_such_policy.npz", "--stage", "hang", "--turn", bad], capture_output=True, text=True, timeout=120)
        assert r.returncode != 0 and "--turn needs a yaw rate" in r.stderr, (bad, r.stderr[-300:])
    r = subprocess.run([PY, str(TOOLS / "run_policy.py"), "no_such_policy.npz", "--stage", "hang", "--turn", "fast"], capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "--turn" in r.stderr
