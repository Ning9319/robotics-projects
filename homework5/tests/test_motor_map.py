import math

import pytest

from motor_map import MotorMap
from visibility import load_config


@pytest.fixture
def mm():
    return MotorMap(load_config()['motor'])


def test_drive_round_trip(mm):
    left, right, w = mm.drive(0.25, 0.1)
    kind, v, omega = mm.inverse(left, right)
    assert kind == 'drive'
    assert v == pytest.approx(0.25) and omega == pytest.approx(w) and w == pytest.approx(0.1)


def test_steer_limit_reports_actual_omega(mm):
    _, _, w = mm.drive(0.25, 1.0)
    assert w == pytest.approx(2 * mm.k * mm.max_steer / mm.w_drive)
    assert w < 1.0


def test_straight_drive_uses_trim(mm):
    left, right, w = mm.drive(0.25, 0.0)
    assert left > right and w == 0.0          # trim steers right to cancel the left drift


def test_spin_direction_and_duration(mm):
    l, r, d_ccw = mm.spin(math.radians(90))
    assert l < 0 < r
    assert d_ccw == pytest.approx(math.radians(90) / mm.spin_rate(True), rel=1e-6)
    l, r, d_cw = mm.spin(math.radians(-90))
    assert l > 0 > r
    coast = math.radians(mm.model.cw_offset)
    assert d_cw == pytest.approx((math.radians(90) - coast) / mm.spin_rate(False))
    assert mm.spin(math.radians(1))[2] == mm.min_pulse
    assert mm.inverse(l, r)[0] == 'spin'
