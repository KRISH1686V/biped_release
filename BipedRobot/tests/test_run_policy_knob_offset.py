"""run_policy.py --heading-offset-by-knob (29 Nov 2026): the heading offset follows the knob (simulator: W90 s13 drifts left more as the knob tightens).
Parsing, the straight-line table, bad values stopped before anything loads, and the control loop setting the offset from the knob in use, before and
after a --budget-switch. Stand-in robot and policy, so no biped_ws and no servos are needed. Run by path from the workspace root."""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO.parent / "robot_runner"
sys.path.insert(0, str(TOOLS))
import run_policy as rp  # noqa: E402

PY = sys.executable


def test_table_is_parsed_sorted_and_interpolated():
    t = rp.knob_offset_table("1:-3.8,0.5:-2.4,0:1.1")
    assert t == [(0.0, 1.1), (0.5, -2.4), (1.0, -3.8)]
    assert rp.knob_offset_deg(t, [1, 1, 1]) == pytest.approx(-3.8)
    assert rp.knob_offset_deg(t, [0.5, 0.5, 0.5]) == pytest.approx(-2.4)
    assert rp.knob_offset_deg(t, [0, 0, 0]) == pytest.approx(1.1)
    assert rp.knob_offset_deg(t, [0.75, 0.75, 0.75]) == pytest.approx(-3.1)
    assert rp.knob_offset_deg(t, [0.0, 0.5, 1.0]) == pytest.approx(-2.4), "the knob is the mean of the three u"
    assert rp.knob_offset_deg(rp.knob_offset_table("0.5:-2"), [1, 1, 1]) == pytest.approx(-2.0), "one point: the same offset everywhere"


@pytest.mark.parametrize("bad", ["", "1", "1:-3.8,1:-2", "2:-1", "-0.1:1", "1:40", "a:b", "1;-3"])
def test_bad_tables_raise(bad):
    with pytest.raises(ValueError):
        rp.knob_offset_table(bad)


def test_bad_values_stop_before_anything_else():
    for bad in ("1:-3.8,1:-2", "2:-1", "1:40", "x"):
        r = subprocess.run([PY, str(TOOLS / "run_policy.py"), "no_such_policy.npz", "--stage", "hang", "--heading-offset-by-knob", bad],
                           capture_output=True, text=True, timeout=120)
        assert r.returncode != 0 and "--heading-offset-by-knob needs U:DEG pairs" in r.stderr, (bad, r.stderr[-300:])
    r = subprocess.run([PY, str(TOOLS / "run_policy.py"), "no_such_policy.npz", "--stage", "hang", "--heading-offset-by-knob", "1:-3", "--heading-offset-deg", "-4"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "not both" in r.stderr, r.stderr[-300:]


class Core:
    default = np.zeros(12, np.float32)

    def __init__(self):
        self.heading_offset = math.radians(-9.0)  # what main sets before the loop; the loop must replace it when a table is given
        self.seen = []

    def reset(self):
        pass

    def step(self, q, qd, gyro, gravity, command, u, ramp, **kw):
        self.seen.append(math.degrees(self.heading_offset))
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


def run(table, u_switch=None):
    core = Core()
    rp.control_loop(core, Robot(), [0.1, 0.0, 0.0], np.ones(3, np.float32), 1.0, 1.0, 0.0, lambda s: None, clock=Clock(), u_switch=u_switch,
                    offset_table=table)
    return np.array(core.seen)


def test_offset_follows_the_knob_through_a_switch():
    seen = run(rp.knob_offset_table("1:-3.8,0.5:-2.4,0:1.1"), (20, np.zeros(3, np.float32)))
    assert len(seen) == 50
    assert np.allclose(seen[:20], -3.8) and np.allclose(seen[20:], 1.1)


def test_without_a_table_the_offset_is_left_alone():
    seen = run(None, (20, np.zeros(3, np.float32)))
    assert np.allclose(seen, -9.0)
