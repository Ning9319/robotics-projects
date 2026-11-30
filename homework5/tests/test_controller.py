import math

import numpy as np
import pytest

from controller import Command, Controller, MotionHistory
from localizer import measurement_model, wrap_angle as wrap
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
    assert abs(ctl.pending_angle) == pytest.approx(math.radians(cfg['control']['max_turn_step_deg']))
    # the motor is told desired / learned spin gain
    assert cmd.angle == pytest.approx(ctl.pending_angle / ctl.spin_gain[ctl.pending_angle > 0])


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


def test_spin_gain_learned_from_tags_after_turn(cfg):
    cfg['control']['initial_spin_gain_ccw'] = 1.0
    cfg['control']['spin_gain_alpha'] = 1.0
    ctl = Controller(cfg)
    true = np.array([1.2, 1.2, 0.0])
    ctl.loc.reset(true, np.diag([1e-4, 1e-4, math.radians(1) ** 2]))
    ctl.coverage.legs[0].b[:] = [1.2, 2.0]           # make Coverage want a +90 deg turn
    ctl.coverage.legs[0].a[:] = [1.2, 1.2]
    cmd = ctl.tick(0.0)
    assert cmd.kind == 'turn' and cmd.angle == pytest.approx(math.radians(35))
    true[2] = math.radians(56)                       # the rover really turned 56 deg (gain 1.6)
    ctl.on_turn_done(0.4)
    t = 0.4
    for _ in range(80):                               # stand still 4 s, frames arrive
        t += 0.05
        ctl.on_frame(t, t - 0.01, frame_from(ctl, true, [3, 6, 4, 5]))
        ctl.tick(t)
    assert ctl.spin_gain[True] == pytest.approx(1.6, abs=0.03)
    assert abs(wrap(ctl.loc.x[2] - true[2])) < math.radians(1.5)


def test_stuck_timeout_stops_the_run(cfg):
    ctl = Controller(cfg)
    ctl.tick(0.0)
    cmd = ctl.tick(cfg['control']['stuck_timeout_s'] + 1.0)
    assert ctl.finished == 'stuck' and cmd.kind == 'stop'


def test_repeated_relocalize_on_shift_leg_skips_it(cfg):
    ctl = Controller(cfg)
    cov = ctl.coverage
    cov.i = 1                                       # leg 1 is the first shift leg
    assert cov.leg.kind == 'shift'
    cov.reloc_on_leg = cfg['control']['reloc_skip_shift_after'] - 1
    ctl.loc.P[2, 2] = math.radians(30) ** 2         # heading lost -> Relocalize fires
    ctl.loc.x[:2] = cov.leg.a
    ctl.tick(0.0)
    assert ctl.active == 'RELOCALIZE' and cov.skip_pending
    ctl.behaviors[2].phase = None                   # relocalization finished
    ctl.loc.P[2, 2] = math.radians(1) ** 2
    ctl.tick(0.1)
    assert cov.i == 2 and any(e[1] == 'skip_leg' for e in ctl.events)
