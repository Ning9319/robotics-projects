"""Controller commands -> rover wheel commands (and back, for the test bridge).

Uses the HW1 differential-drive model (robot_control/waypoint_controller.Model)
with the HW1 calibration file and the HW3 field overrides in config.yaml
`motor`:
  driving:  v = k (L + R) / 2,   omega = k (R - L) / W_drive,  plus a trim that
            only cancels the rover's own drift (not part of the predicted motion)
  spinning: L = -R = -/+ spin_cmd for a duration from the HW1 spin rate, minus
            the coast after the wheels stop (CCW and CW calibrated separately)
"""
import math
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'robot_control'))
from robot_control.waypoint_controller import Model  # noqa: E402  (HW1, reused)


class MotorMap:
    def __init__(self, motor_cfg):
        m = Model()
        hw1 = yaml.safe_load((ROOT / motor_cfg['hw1_calibration']).read_text())
        for key, value in hw1['velocity_control']['ros__parameters'].items():
            if hasattr(m, key):
                setattr(m, key, value)
        m.trim = motor_cfg['trim']
        m.spin_offset = motor_cfg['spin_offset_deg']
        m.cw_offset = motor_cfg['cw_offset_deg']
        self.model = m
        self.k = m.speed_per_cmd
        self.w_drive = motor_cfg['drive_wheel_base_m']
        self.max_steer = motor_cfg['max_steer_cmd']
        self.min_pulse = motor_cfg['min_pulse_s']
        # Measured in-place spin rates on the field (calibrate_spin.py); None = HW1 model.
        self.rate_override = {True: motor_cfg.get('ccw_spin_rate_deg_s'),
                              False: motor_cfg.get('cw_spin_rate_deg_s')}

    def drive(self, v, omega):
        """(v, omega) -> (left, right, omega actually commanded after the steer limit)."""
        base = v / self.k
        steer = omega * self.w_drive / (2 * self.k)
        steer = max(-self.max_steer, min(self.max_steer, steer))
        left = base * (1 + self.model.trim) - steer
        right = base * (1 - self.model.trim) + steer
        return left, right, 2 * self.k * steer / self.w_drive

    def spin(self, angle):
        """In-place turn by `angle` (rad, CCW +) -> (left, right, duration_s)."""
        ccw = angle > 0
        rate = self.spin_rate(ccw)
        coast = math.radians(self.model.spin_offset if ccw else self.model.cw_offset)
        duration = min(3.0, max(self.min_pulse, (abs(angle) - coast) / rate))
        c = self.model.spin_cmd
        return (-c, c, duration) if ccw else (c, -c, duration)

    def spin_rate(self, ccw):
        r = self.rate_override[ccw]
        return math.radians(r) if r else self.model.spin_rate(clockwise=not ccw)

    def inverse(self, left, right):
        """Wheel command -> ('spin', omega) or ('drive', v, omega); test bridge only."""
        if abs(left + right) < 1e-6 and abs(left) > 1e-6:
            ccw = right > left
            return ('spin', (1 if ccw else -1) * self.spin_rate(ccw))
        # undo the trim: left = b(1+t) - s, right = b(1-t) + s
        base = (left + right) / 2
        steer = (right - left) / 2 + base * self.model.trim
        return ('drive', self.k * base, 2 * self.k * steer / self.w_drive)
