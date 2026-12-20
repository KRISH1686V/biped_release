"""run_policy.py --heading-source imu and --heading-offset-deg (27 Nov 2026). The heading input can come from the IMU's orientation (robot_yaw of the
quaternion, unwrapped from the start) instead of the summed gyro. Checked: robot_yaw is the simulator's torso yaw; tilting alone does not change it; the
mount is honoured; the control loop unwraps past +-180 deg, logs it on every run, and feeds it (plus the offset) to the policy only when asked."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
HW = ROOT / "robot_runner"
PICK = ROOT / "robot_runner/policies/policy_r18bGcaps_s11.npz"
sys.path.insert(0, str(HW))
import run_policy as rp  # noqa: E402


def quat(yaw=0.0, pitch=0.0, roll=0.0):
    """w,x,y,z of R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cy, sy, cp, sp, cr, sr = (math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2), math.cos(roll / 2), math.sin(roll / 2))
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def sim_yaw(q):
    """The simulator's torso yaw (straight_check.yaw), in rad."""
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def test_same_as_the_simulator_yaw():
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = rng.normal(size=4); q /= np.linalg.norm(q)
        assert rp.robot_yaw(q, np.eye(3)) == pytest.approx(sim_yaw(q), abs=1e-9)


def test_tilt_alone_does_not_change_it():
    for pitch, roll in ((0.1, 0.0), (0.0, -0.09), (0.2, 0.15)):
        assert rp.robot_yaw(quat(0.3, pitch, roll), np.eye(3)) == pytest.approx(0.3, abs=1e-9)


def test_mount_is_honoured():
    """A sensor turned 90 deg on the robot ('-y,x,z': robot forward = sensor -y... as imu_mount reads it): a robot turn of d still reads as d."""
    m = rp.imu_mount("-y,x,z")
    a, b = rp.robot_yaw(quat(0.2), m), rp.robot_yaw(quat(0.2 + 0.4), m)
    assert math.remainder(b - a, 2 * math.pi) == pytest.approx(0.4, abs=1e-9)


class TurningRobot:
    """Stands still in the joints, gyro reads 0, while the IMU orientation turns left at RATE rad/s: only the IMU source can see the turn."""
    RATE = 3.0  # fast, so 2 s pass 180 deg
    volts, temp, missed, joints = 12.0, 30.0, [0], []

    def __init__(self, default):
        self.q, self.mount, self.k, self.last_imu = default.astype(np.float32), np.eye(3), 0, None

    def read_joints(self):
        return self.q.copy()

    def read_imu(self):
        self.last_imu = (quat(self.RATE * self.k * 0.02, 0.05, -0.04), (0.0, 0.0, 0.0)); self.k += 1
        return np.zeros(3, np.float32), np.array([0.0, 0.0, -1.0], np.float32)

    def write(self, target):
        self.q = np.asarray(target, np.float32)


class Clock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep_until(self, t):
        self.t = max(self.t, t)


@pytest.fixture()
def core():
    if not PICK.exists():
        pytest.skip("robot pick export not present")
    return rp.PolicyCore(str(PICK))


def heading_index(core):
    return 9 + 42 * core.history + (2 if core.clock_hz else 0) + 1


@pytest.mark.parametrize("from_imu,offset_deg", [(True, 0.0), (True, -4.7), (False, -4.7), (False, 0.0)])
def test_control_loop_feeds_and_logs_it(core, from_imu, offset_deg):
    core.heading_offset = math.radians(offset_deg)
    robot, log, seen = TurningRobot(core.default), [], []
    real_step = core.step

    def spy(*a, **k):
        out = real_step(*a, **k); seen.append(float(core.last_obs[heading_index(core)])); return out
    core.step = spy
    rp.control_loop(core, robot, [0.1, 0.0, 0.0], np.ones(3, np.float32), 2.0, 1.0, 0.0, lambda s: None, clock=Clock(), log=log, heading_from_imu=from_imu)
    col = np.array([row[-1] for row in log])
    expect = TurningRobot.RATE * 0.02 * np.arange(len(col))  # unwrapped, passes pi at about 1 s
    assert col[-1] > math.pi and np.allclose(col, expect, atol=1e-6), "imu_heading is logged, unwrapped, on every run"
    want = np.clip(core.heading_scale * ((expect if from_imu else 0.0) + math.radians(offset_deg)), -core.heading_clip, core.heading_clip)
    assert np.allclose(seen, want, atol=1e-5)


def test_imu_source_needs_an_orientation(core):
    class NoOrientation(TurningRobot):
        def read_imu(self):
            return np.zeros(3, np.float32), np.array([0.0, 0.0, -1.0], np.float32)
    with pytest.raises(rp.Abort, match="orientation"):
        rp.control_loop(core, NoOrientation(core.default), [0.1, 0.0, 0.0], np.ones(3, np.float32), 0.2, 1.0, 0.0, lambda s: None, clock=Clock(), heading_from_imu=True)


def test_options_parse():
    for bad in (["--heading-source", "camera"], ["--heading-offset-deg", "left"]):
        with pytest.raises(SystemExit) as e:
            rp.main(["x.npz", *bad])
        assert e.value.code == 2
    assert "imu_heading" in rp.LOG_COLUMNS
