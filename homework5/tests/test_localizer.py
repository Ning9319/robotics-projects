import math

import numpy as np
import pytest

from localizer import Localizer, measurement_model, motion_model, wrap_angle
from visibility import VisibilityModel, load_config


@pytest.fixture
def cfg():
    return load_config()


def landmarks(cfg):
    return {k: (t['x'], t['y']) for k, t in cfg['landmarks']['tags'].items()}


def obs_from(pose, lm, ids):
    out = []
    for t in ids:
        z, _, _ = measurement_model(np.asarray(pose, float), np.asarray(lm[t], float))
        out.append((t, z[0], z[1]))
    return out


def test_jacobian_with_latency_matches_numeric(cfg):
    loc = Localizer(landmarks(cfg), cfg['localization'], pose=(1.0, 0.8, 0.3))
    back = (0.07, 0.2)
    lm = loc.landmarks[10]

    def h(x):
        xc, _, _, _ = motion_model(x, -back[0], -back[1])
        return measurement_model(xc, lm)[0]

    xc, Fb, _, _ = motion_model(loc.x, -back[0], -back[1])
    H = measurement_model(xc, lm)[1] @ Fb
    num = np.zeros((2, 3))
    for i in range(3):
        dx = np.zeros(3)
        dx[i] = 1e-6
        num[:, i] = (h(loc.x + dx) - h(loc.x - dx)) / 2e-6
    assert np.allclose(H, num, atol=1e-5)


def test_converges_from_offset_start(cfg):
    lm = landmarks(cfg)
    true = np.array([1.2, 1.0, 0.0])
    loc = Localizer(lm, cfg['localization'], pose=(1.25, 0.96, math.radians(4)),
                    cov=np.diag([0.05 ** 2, 0.05 ** 2, math.radians(5) ** 2]))
    for _ in range(20):
        loc.update_frame(obs_from(true, lm, [5, 10, 7]))
    assert np.linalg.norm(loc.x[:2] - true[:2]) < 0.005
    assert abs(wrap_angle(loc.x[2] - true[2])) < math.radians(0.3)


def test_gate_rejects_outlier(cfg):
    lm = landmarks(cfg)
    true = np.array([1.2, 1.0, 0.0])
    loc = Localizer(lm, cfg['localization'], pose=true)
    (t, r, b), = obs_from(true, lm, [10])
    assert loc.update(t, r + 0.5, b) == 'rejected'
    assert loc.rejected_streak == 1
    assert loc.update(t, r, b) == 'updated' and loc.rejected_streak == 0
    assert loc.update(99, 1.0, 0.0) == 'unknown'


def test_latency_compensation(cfg):
    """Detections taken 0.3 s earlier while driving at 0.25 m/s: applying them at
    the capture pose keeps the estimate right; ignoring the latency drags it back."""
    lm = landmarks(cfg)
    v, dt, lag = 0.25, 0.1, 0.3
    errs = {}
    for compensate in (True, False):
        true = np.array([0.4, 1.0, 0.0])
        loc = Localizer(lm, cfg['localization'], pose=true)
        hist = [true.copy()]
        for _ in range(40):
            true, _, _, _ = motion_model(true, v * dt, 0.0)
            hist.append(true.copy())
            loc.predict(v * dt, 0.0)
            k = min(len(hist) - 1, int(round(lag / dt)))
            captured = hist[-1 - k]
            back = (v * dt * k, 0.0) if compensate else (0.0, 0.0)
            loc.update_frame(obs_from(captured, lm, [5, 10, 7]), back=back)
        errs[compensate] = np.linalg.norm(loc.x[:2] - true[:2])
    assert errs[True] < 0.005
    assert errs[False] > 0.03


def test_solve_pose_without_guess(cfg):
    lm = landmarks(cfg)
    loc = Localizer(lm, cfg['localization'])
    true = np.array([1.6, 0.7, math.radians(-30)])
    res = loc.solve_pose(obs_from(true, lm, [7, 10]))
    assert res is not None
    pose, cov, _ = res
    assert np.linalg.norm(pose[:2] - true[:2]) < 1e-3
    assert abs(wrap_angle(pose[2] - true[2])) < 1e-3
    assert loc.solve_pose(obs_from(true, lm, [7])) is None


def test_drive_row_with_biased_motion_and_visible_tags(cfg):
    """Closed loop along one row: the true rover drives 4.7 % short and drifts
    0.5 deg/m (HW3 field data); tags come from the visibility model with
    noise and 0.27 s latency. The filter must stay within a few cm."""
    rng = np.random.default_rng(0)
    lm = landmarks(cfg)
    vis = VisibilityModel(cfg)
    ids = list(vis.ids)
    start = np.array([0.30, 0.82, 0.0])            # a row between two right-wall tags
    true, loc = start.copy(), Localizer(lm, cfg['localization'], pose=start)
    v, dt, lag = 0.25, 0.1, 0.3
    hist, worst = [true.copy()], 0.0
    while true[0] < 2.14:
        true, _, _, _ = motion_model(true, 0.953 * v * dt, math.radians(0.5) * v * dt)
        hist.append(true.copy())
        loc.predict(v * dt, 0.0)
        k = min(len(hist) - 1, int(round(lag / dt)))
        cap = hist[-1 - k]
        o = vis.observe(np.array([cap[0]]), np.array([cap[1]]), np.array([cap[2]]))
        obs = [(ids[j], o['range'][0, j] + rng.normal(0, 0.01),
                o['bearing'][0, j] + rng.normal(0, math.radians(0.5)))
               for j in range(len(ids)) if o['visible'][0, j]]
        loc.update_frame(obs, back=(v * dt * k, 0.0))   # commanded motion since capture
        worst = max(worst, np.linalg.norm(loc.x[:2] - true[:2]))
    assert worst < 0.04, worst
