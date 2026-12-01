"""EKF localization against the known tag map (pure numpy).

State s = (x, y, theta) of the robot reference point. Prediction uses the
commanded motion (no encoders); each update uses the range/bearing of one tag.
Motion and measurement models are reused from the HW3 EKF-SLAM.

Camera latency: a detection is evaluated at the pose where the image was
taken. The caller passes the motion `back` = (d, a) since the capture time;
the filter steps back along it and chains the Jacobian through that step.
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'homework3'))
from ekf_slam import measurement_model, motion_model, wrap_angle  # noqa: E402  (HW3)


class Localizer:
    def __init__(self, landmarks, loc_cfg, pose=(0.0, 0.0, 0.0), cov=None):
        """landmarks: {tag_id: (x, y)}; loc_cfg: the `localization` block of config.yaml."""
        self.landmarks = {int(k): np.asarray(v, float) for k, v in landmarks.items()}
        c = loc_cfg
        self.q = (c['var_forward_per_m'], c['var_lateral_per_m'],
                  c['var_heading_per_m'], c['var_heading_per_rad'])
        self.turn_pos_var = c['turn_pos_std_m'] ** 2
        self.turn_yaw_var = math.radians(c['turn_heading_std_deg']) ** 2
        self.r_base, self.r_per_m = c['range_std_base_m'], c['range_std_per_m']
        self.bearing_std = math.radians(c['bearing_std_deg'])
        self.gate = c['gate_chi2']
        self.reset(pose, cov)

    def reset(self, pose, cov=None):
        self.x = np.array(pose, dtype=float)
        self.x[2] = wrap_angle(self.x[2])
        self.P = (np.diag([0.02 ** 2, 0.02 ** 2, math.radians(3) ** 2]) if cov is None
                  else np.array(cov, dtype=float))
        self.rejected_streak = 0     # consecutive gated detections
        self.last_nis = float('nan')
        self.n_updates = 0
        self.n_rejected = 0

    @property
    def pose(self):
        return self.x.copy()

    @property
    def std(self):
        """(std_x, std_y, std_theta)."""
        return np.sqrt(np.maximum(np.diag(self.P), 0.0))

    def position_std_max(self):
        """Semi-major axis of the 1-sigma position ellipse (m)."""
        return float(math.sqrt(max(np.linalg.eigvalsh(self.P[:2, :2]).max(), 0.0)))

    # ------------------------------------------------------------- predict
    def predict(self, d, a):
        """Drive d metres and turn a radians; Q grows with the motion."""
        if d == 0.0 and a == 0.0:
            return
        self.x, F, _, V = motion_model(self.x, d, a)
        qf, ql, qhm, qhr = self.q
        M = np.diag([qf * abs(d), ql * abs(d), qhr * abs(a) + qhm * abs(d)])
        self.P = F @ self.P @ F.T + V @ M @ V.T
        self.P = 0.5 * (self.P + self.P.T)

    def end_turn(self):
        """Per-turn noise: pivot shift and a fixed over/under-rotation."""
        self.P[:2, :2] += np.eye(2) * self.turn_pos_var
        self.P[2, 2] += self.turn_yaw_var

    # -------------------------------------------------------------- update
    def measurement_noise(self, rng):
        s = self.r_base + self.r_per_m * rng
        return np.diag([s ** 2, self.bearing_std ** 2])

    def update(self, tag_id, rng, bearing, back=(0.0, 0.0), extra_R=None):
        """One detection; back = motion (d, a) since the image was captured.
        Returns 'updated', 'rejected' (gate), 'unknown' (not in map) or 'skipped'."""
        tag_id = int(tag_id)
        if tag_id not in self.landmarks:
            return 'unknown'
        if not (math.isfinite(rng) and math.isfinite(bearing)) or rng < 1e-3:
            return 'skipped'
        R = self.measurement_noise(rng)
        if extra_R is not None:
            R = R + np.asarray(extra_R, float)
        # Pose at capture time = motion model with negated inputs.
        xc, Fb, _, _ = motion_model(self.x, -back[0], -back[1])
        z_hat, H_r, _ = measurement_model(xc, self.landmarks[tag_id])
        H = H_r @ Fb
        y = np.array([rng, bearing]) - z_hat
        y[1] = wrap_angle(y[1])
        S = H @ self.P @ H.T + R
        self.last_nis = float(y @ np.linalg.solve(S, y))
        if self.last_nis > self.gate:
            self.rejected_streak += 1
            self.n_rejected += 1
            return 'rejected'
        K = np.linalg.solve(S, H @ self.P).T
        self.x = self.x + K @ y
        self.x[2] = wrap_angle(self.x[2])
        I_KH = np.eye(3) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T      # Joseph form
        self.P = 0.5 * (self.P + self.P.T)
        self.rejected_streak = 0
        self.n_updates += 1
        return 'updated'

    def update_frame(self, observations, back=(0.0, 0.0), extra_R=None):
        """observations: (tag_id, range, bearing) tuples from ONE image."""
        return {tid: self.update(tid, r, b, back, extra_R) for tid, r, b in observations}

    # ------------------------------------------------------ re-localization
    def solve_pose(self, observations, guess=None, iters=20):
        """Pose from >= 2 known tags in one frame (Gauss-Newton).

        Without a guess, several starting headings are tried, so this also
        works when the robot is lost. Returns (pose, cov, rms_bearing) or None."""
        obs = [(int(t), r, b) for t, r, b in observations if int(t) in self.landmarks]
        if len(obs) < 2:
            return None
        if guess is not None:
            starts = [np.asarray(guess, float)]
        else:
            t0, r0, b0 = obs[0]
            starts = []
            for th in np.radians(np.arange(0, 360, 30)):
                p = self.landmarks[t0] - r0 * np.array([math.cos(th + b0), math.sin(th + b0)])
                starts.append(np.array([p[0], p[1], th]))
        best = None
        for s in starts:
            x = s.copy()
            for _ in range(iters):
                J, res, W = [], [], []
                for t, r, b in obs:
                    zh, Hr, _ = measurement_model(x, self.landmarks[t])
                    J.append(Hr)
                    res.append([r - zh[0], wrap_angle(b - zh[1])])
                    W.append(np.linalg.inv(self.measurement_noise(r)))
                J, res = np.vstack(J), np.concatenate(res)
                Wb = np.zeros((len(res), len(res)))
                for i, w in enumerate(W):
                    Wb[2 * i:2 * i + 2, 2 * i:2 * i + 2] = w
                A = J.T @ Wb @ J
                try:
                    dx = np.linalg.solve(A, J.T @ Wb @ res)
                except np.linalg.LinAlgError:
                    break
                x = x + dx
                x[2] = wrap_angle(x[2])
                if np.linalg.norm(dx) < 1e-7:
                    break
            cost = float(res @ Wb @ res)
            if best is None or cost < best[0]:
                try:
                    cov = np.linalg.inv(A)
                except np.linalg.LinAlgError:
                    continue
                best = (cost, x.copy(), cov, float(np.sqrt(np.mean(res[1::2] ** 2))))
        if best is None:
            return None
        return best[1], best[2], best[3]
