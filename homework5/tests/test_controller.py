import math

import numpy as np
import pytest

from controller import Command, Controller, MotionHistory
from localizer import measurement_model
from simulator import simulate, summarize
from visibility import load_config


@pytest.fixture
def cfg():
    return load_config()


def frame_from(ctl, pose, ids):
    out = []
    for t in ids:
        z, _, _ = measurement_model(np.asarray(pose, float), ctl.loc.landmarks[t])
        out.append((t, z[0], z[1]))
    return out


def test_motion_history():
    h = MotionHistory()
    h.add(0.0, 1.0, 0.2, 0.0)
    h.add(1.0, 1.5, 0.0, 1.0)
    assert h.motion_between(0.5, 1.2) == pytest.approx((0.1, 0.2))
    assert h.turned_between(1.2, 2.0) and not h.turned_between(0.1, 0.9)


def test_coverage_drives_first_row(cfg):
    ctl = Controller(cfg)
    cmd = ctl.tick(0.0)
    assert ctl.active == 'COVERAGE' and cmd.kind == 'drive' and cmd.v > 0
    assert abs(cmd.omega) < 1e-6


def test_boundary_turns_back_when_estimate_leaves_region(cfg):
    ctl = Controller(cfg)
    ctl.tick(0.0)
    x0, x1, y0, y1 = ctl.region
    ctl.loc.x[:] = [x1 + 0.10, (y0 + y1) / 2, 0.0]       # outside, heading outward
    cmd = ctl.tick(0.05)
    assert ctl.active == 'BOUNDARY' and cmd.kind == 'turn'
    # first step back toward the center, limited to the longest safe spin
    assert abs(cmd.angle) == pytest.approx(math.radians(cfg['control']['max_turn_step_deg']))


def test_relocalize_solves_pose_from_two_tags(cfg):
    ctl = Controller(cfg)
    true = np.array([1.2, 1.2, 0.0])
    ctl.loc.reset([1.0, 1.4, 0.5], np.diag([0.2, 0.2, 0.5]))   # lost and wrong
    t = 0.0
    cmd = ctl.tick(t)
    assert ctl.active == 'RELOCALIZE' and cmd.kind == 'stop'
    for _ in range(60):                                   # 3 s standing still, frames arrive
        t += 0.05
        ctl.on_frame(t, t - 0.01, frame_from(ctl, true, [5, 10, 7]))
        cmd = ctl.tick(t)
        if ctl.active != 'RELOCALIZE':
            break
    assert ctl.active == 'COVERAGE'
    assert np.linalg.norm(ctl.loc.x[:2] - true[:2]) < 0.01


def test_full_simulated_run(cfg):
    ctl, rows, contacts, plan = simulate(cfg, seed=1)
    s, _ = summarize(cfg, ctl, rows, contacts, plan, 1)
    assert s['finished'] == 'done'
    assert s['coverage_guaranteed_rect_pct'] >= 99.9
    assert s['wall_contact_ticks'] == 0
