"""HW5 step 4: EKF localization against the known landmark map (pure numpy).

State  s = [x, y, theta] of the robot reference point in the world frame.
Input  u = (d, a): distance driven along the mid-turn heading and rotation,
       from the commanded wheel speeds (HW1 model; the rover has no encoders).
Meas.  z = [range, bearing] of ONE AprilTag with a known world position.

Compared with the HW3 EKF-SLAM (homework3/ekf_slam.py, whose motion and
measurement models are reused) the landmarks are fixed map entries, so the
state is only the robot pose. Two additions for continuous driving:

* Camera latency. HW3 images arrived 0.27 s (median) after capture, 7 cm at
  0.25 m/s. A detection is therefore evaluated at the pose where the image
  was TAKEN: the caller passes the motion (d, a) since the capture time, the
  filter steps back along it, and the Jacobian is chained through that step.
  The uncertainty of the timestamp is added to R by the caller (extra_R).
* Global re-localization. With unique tag IDs, >= 2 tags in one frame fix the
  pose by Gauss-Newton on their range/bearing (solve_pose), used to start
  the filter or to recover after the gate rejected everything for a while.
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'homework3'))
from ekf_slam import measurement_model, motion_model, wrap_angle  # noqa: E402  (HW3, reused)


class Localizer:
    def __init__(self, landmarks, loc_cfg, pose=(0.0, 0.0, 0.0), cov=None):
        """landmarks: {tag_id: (x, y)}; loc_cfg: the `localization` block of config.yaml."""
        self.landmarks = {int(k): np.asarray(v, float) for k, v in landmarks.items()}
        c = loc_cfg
        self.q = (c['var_forward_per_m'], c['var_lateral_per_m'],
                  c['var_heading_per_m'], c['var_heading_per_rad'])
        self.turn_pos_var = c['turn_pos_std_m'] ** 2
        self.turn_yaw_var = math.radians(c.get('turn_heading_std_deg', 0.0)) ** 2
        self.iterations = int(c.get('iekf_iterations', 1))
        self.r_base, self.r_per_m = c['range_std_base_m'], c['range_std_per_m']
        self.bearing_std = math.radians(c['bearing_std_deg'])
        self.gate = c['gate_chi2']
        self.reset(pose, cov)

    # ---------------------------------------------------------------- state
    def reset(self, pose, cov=None):
        self.x = np.array(pose, dtype=float)
        self.x[2] = wrap_angle(self.x[2])
        self.P = np.diag([0.02 ** 2, 0.02 ** 2, math.radians(3) ** 2]) if cov is None \
            else np.array(cov, dtype=float)
        self.rejected_streak = 0     # consecutive rejected detections (any tag)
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
        """Largest position std (m): semi-major axis of the 1-sigma ellipse."""
        return float(math.sqrt(max(np.linalg.eigvalsh(self.P[:2, :2]).max(), 0.0)))

    # ------------------------------------------------------------- predict
    def predict(self, d, a):
        """x = f(x, u),  P = F P F^T + Q(u); Q grows with the commanded motion."""
        if d == 0.0 and a == 0.0:
            return
        self.x, F, _, V = motion_model(self.x, d, a)
        qf, ql, qhm, qhr = self.q
        M = np.diag([qf * abs(d), ql * abs(d), qhr * abs(a) + qhm * abs(d)])
        self.P = F @ self.P @ F.T + V @ M @ V.T
        self.P = 0.5 * (self.P + self.P.T)

    def predict_velocity(self, v, omega, dt):
        self.predict(v * dt, omega * dt)

    def end_turn(self):
        """Extra noise once per in-place turn: a skid-steer rover does not pivot
        exactly about the reference point (HW3: ~1.4 cm per axis), and each spin
        has a fixed over/under-rotation that does not scale with the angle."""
        self.P[:2, :2] += np.eye(2) * self.turn_pos_var
        self.P[2, 2] += self.turn_yaw_var

    def inflate(self, pos_std, yaw_std):
        self.P += np.diag([pos_std ** 2, pos_std ** 2, yaw_std ** 2])

    # -------------------------------------------------------------- update
    def measurement_noise(self, rng):
        s = self.r_base + self.r_per_m * rng
        return np.diag([s ** 2, self.bearing_std ** 2])

    def update(self, tag_id, rng, bearing, back=(0.0, 0.0), extra_R=None, gate=True):
        """One detection. back = motion (d, a) between image capture and now.

        Returns 'updated', 'rejected' (Mahalanobis gate), 'unknown' (tag not
        in the map) or 'skipped' (invalid numbers)."""
        tag_id = int(tag_id)
        if tag_id not in self.landmarks:
            return 'unknown'
        if not (math.isfinite(rng) and math.isfinite(bearing)) or rng < 1e-3:
            return 'skipped'
        R = self.measurement_noise(rng)
        if extra_R is not None:
            R = R + np.asarray(extra_R, float)
        z = np.array([rng, bearing])

        def linearize(x):
            # Pose at capture time: undo the motion since then. Undoing the
            # motion-model step (d, a) is the same model with negated inputs.
            xc, Fb, _, _ = motion_model(x, -back[0], -back[1])
            z_hat, H_r, _ = measurement_model(xc, self.landmarks[tag_id])
            return z_hat, H_r @ Fb                    # chain rule: d h / d x_now

        x0, P = self.x.copy(), self.P
        z_hat, H = linearize(x0)
        y = z - z_hat
        y[1] = wrap_angle(y[1])
        S = H @ P @ H.T + R
        self.last_nis = float(y @ np.linalg.solve(S, y))
        if gate and self.last_nis > self.gate:
            self.rejected_streak += 1
            self.n_rejected += 1
            return 'rejected'
        # Iterated EKF (Gauss-Newton on the MAP cost): re-linearize h at the
        # current iterate. One iteration is the ordinary EKF update.
        xi = x0
        for _ in range(max(1, self.iterations)):
            z_hat, H = linearize(xi)
            r = z - z_hat - H @ (x0 - xi)
            r[1] = wrap_angle(r[1])
            S = H @ P @ H.T + R
            K = np.linalg.solve(S, H @ P).T
            x_new = x0 + K @ r
            x_new[2] = wrap_angle(x_new[2])
            done = np.linalg.norm(x_new - xi) < 1e-6
            xi = x_new
            if done:
                break
        self.x = xi
        I_KH = np.eye(3) - K @ H
        self.P = I_KH @ P @ I_KH.T + K @ R @ K.T      # Joseph form
        self.P = 0.5 * (self.P + self.P.T)
        self.rejected_streak = 0
        self.n_updates += 1
        return 'updated'

    def update_frame(self, observations, back=(0.0, 0.0), extra_R=None):
        """observations: iterable of (tag_id, range, bearing) from ONE image."""
        return {tid: self.update(tid, r, b, back, extra_R) for tid, r, b in observations}

    # ------------------------------------------------------ re-localization
    def solve_pose(self, observations, guess=None, iters=20):
        """Pose from >= 2 known tags seen in ONE frame (Gauss-Newton).

        Returns (pose, cov, rms_bearing_rad) or None. Several starting headings
        are tried when no guess is given, so it also works when the robot is
        lost. cov = (J^T R^-1 J)^-1 at the solution."""
        obs = [(int(t), r, b) for t, r, b in observations if int(t) in self.landmarks]
        if len(obs) < 2:
            return None
        starts = [np.asarray(guess, float)] if guess is not None else []
        if not starts:
            t0, r0, b0 = obs[0]
            for th in np.radians(np.arange(0, 360, 30)):
                # place the robot so that the first tag is at its measured range/bearing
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
