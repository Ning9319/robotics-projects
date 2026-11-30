"""HW5 step 5: subsumption controller for the coverage robot (pure Python).

Behaviors, highest priority first. A behavior that wants control returns a
Command and suppresses everything below it; returning None passes control
down. Lower behaviors keep their state while suppressed and resume afterwards.

  STOP        run finished, time limit, localization lost for good, or the
              estimate is outside the physical field  -> wheels off, for good
  BOUNDARY    the estimate left the virtual region (plus a tolerance) while
              heading outward  -> stop, turn back toward the region center
  RELOCALIZE  position/heading uncertainty too large, or the gate rejected
              many detections in a row  -> stop, look, solve the pose from
              >= 2 tags if needed, turn in steps until tags are found
  COVERAGE    follow the boustrophedon legs: align in place, then drive along
              the leg with heading + cross-track feedback

The controller owns the EKF (localizer.py). Its inputs are camera frames
(on_frame) and the clock (tick); its output is one Command per tick:
  drive(v, omega)  continuous, re-sent every tick
  turn(angle)      one in-place rotation, executed open-loop by the runner,
                   which calls on_turn_done() when the rotation has finished
  stop / hold      wheels off / keep executing the current turn
The same class runs in the simulator and in the ROS node.
"""
import math
from dataclasses import dataclass

import numpy as np

from coverage_planner import plan_coverage
from localizer import Localizer, wrap_angle


@dataclass
class Command:
    kind: str                # 'drive' | 'turn' | 'stop' | 'hold'
    v: float = 0.0
    omega: float = 0.0
    angle: float = 0.0       # 'turn': requested rotation, rad, CCW positive
    source: str = ''


@dataclass
class Leg:
    kind: str                # 'row' | 'shift'
    a: np.ndarray
    b: np.ndarray
    row: int

    @property
    def heading(self):
        d = self.b - self.a
        return math.atan2(d[1], d[0])

    @property
    def length(self):
        return float(np.linalg.norm(self.b - self.a))


def make_legs(plan):
    wps = plan.waypoints
    legs = []
    for i in range(0, len(wps), 2):
        s, e = wps[i], wps[i + 1]
        a, b = np.array([s['x'], s['y']]), np.array([e['x'], e['y']])
        if legs:
            legs.append(Leg('shift', legs[-1].b.copy(), a, s['row']))
        legs.append(Leg('row', a, b, s['row']))
    return legs


class MotionHistory:
    """Commanded motion over time: (t_start, t_end, v, omega) segments.
    Used to step a detection back from 'now' to its capture time."""

    def __init__(self, horizon=5.0):
        self.segs = []
        self.horizon = horizon

    def add(self, t0, t1, v, omega):
        if t1 > t0:
            self.segs.append((t0, t1, v, omega))
        while self.segs and self.segs[0][1] < t1 - self.horizon:
            self.segs.pop(0)

    def motion_between(self, t0, t1):
        d = a = 0.0
        for s0, s1, v, w in self.segs:
            lo, hi = max(s0, t0), min(s1, t1)
            if hi > lo:
                d += v * (hi - lo)
                a += w * (hi - lo)
        return d, a

    def turned_between(self, t0, t1):
        return any(v == 0.0 and w != 0.0 and min(s1, t1) > max(s0, t0)
                   for s0, s1, v, w in self.segs)


class Behavior:
    name = ''

    def __init__(self, ctl):
        self.ctl = ctl
        self.c = ctl.cfg['control']

    def step(self, t):           # -> Command or None
        raise NotImplementedError


class Stop(Behavior):
    name = 'STOP'

    def step(self, t):
        ctl = self.ctl
        if ctl.finished is None:
            side = ctl.side
            r = ctl.cfg['robot']['radius_m'] * 0.5
            x, y, _ = ctl.loc.x
            if ctl.coverage_done:
                ctl.finished = 'done'
            elif t - ctl.t0 > self.c['max_run_s']:
                ctl.finished = 'timeout'
            elif ctl.fault:
                ctl.finished = ctl.fault
            elif t - ctl.last_progress_t > self.c.get('stuck_timeout_s', 1e9):
                ctl.finished = 'stuck'
                ctl.log_event(t, 'stop', f'no leg finished for {t - ctl.last_progress_t:.0f} s')
            elif not (r <= x <= side - r and r <= y <= side - r):
                ctl.finished = 'outside_field'
        return Command('stop', source=self.name) if ctl.finished else None


class Boundary(Behavior):
    """Virtual wall: the robot cannot sense walls, so the boundary is a test on
    the localization estimate."""
    name = 'BOUNDARY'

    def __init__(self, ctl):
        super().__init__(ctl)
        self.phase = None
        self.count = 0

    def outward(self):
        x0, x1, y0, y1 = self.ctl.region
        tol = self.c['boundary_tol_m']
        x, y, th = self.ctl.loc.x
        n = np.array([float(x > x1 + tol) - float(x < x0 - tol), float(y > y1 + tol) - float(y < y0 - tol)])
        return n, bool(n.any())

    def step(self, t):
        ctl = self.ctl
        if self.phase is None:
            n, outside = self.outward()
            heading = np.array([math.cos(ctl.loc.x[2]), math.sin(ctl.loc.x[2])])
            if not (outside and ctl.last_cmd.kind == 'drive' and n @ heading > 0):
                return None
            self.count += 1
            ctl.log_event(t, 'boundary', f'estimate {ctl.loc.x[:2].round(3).tolist()} outside')
            x0, x1, y0, y1 = ctl.region
            c = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) - ctl.loc.x[:2]
            self.phase = 'turn'
            step = math.radians(self.c.get('max_turn_step_deg', 180.0))
            a = wrap_angle(math.atan2(c[1], c[0]) - ctl.loc.x[2])
            # first step back toward the center; Coverage then re-aligns in steps
            return Command('turn', angle=max(-step, min(step, a)), source=self.name)
        if ctl.turning:
            return Command('hold', source=self.name)
        if self.phase == 'turn':
            self.phase, self.until = 'settle', t + self.c['settle_s'] + self.c['observe_s']
        if t < self.until:
            return Command('stop', source=self.name)
        self.phase = None                 # hand back; Coverage re-aligns to its leg
        return None


class Relocalize(Behavior):
    name = 'RELOCALIZE'

    def __init__(self, ctl):
        super().__init__(ctl)
        self.phase = None
        self.count = 0

    def lost(self, factor=1.0):
        loc = self.ctl.loc
        return (loc.position_std_max() > factor * self.c['reloc_pos_std_m']
                or loc.std[2] > factor * math.radians(self.c['reloc_yaw_std_deg'])
                or loc.rejected_streak >= self.c['reloc_reject_streak'])

    def start_look(self, t):
        self.phase = 'look'
        self.until = t + self.c['settle_s'] + 2 * self.c['observe_s']
        self.ctl.mark_stopped(t)

    def try_solve(self, t):
        """Re-solve the pose from this stop's frames when the EKF is stuck; then
        fuse all frames of the stop so the uncertainty shrinks right away."""
        ctl = self.ctl
        frame = ctl.best_still_frame()
        if not (frame and len(frame) >= 2):
            return False
        if not (ctl.loc.rejected_streak >= self.c['reloc_reject_streak'] or self.lost()):
            return False
        sol = ctl.loc.solve_pose(frame)
        side = ctl.side
        if sol is not None and not (0 < sol[0][0] < side and 0 < sol[0][1] < side
                                    and sol[2] < math.radians(3.0)):
            ctl.log_event(t, 'relocalize', f'rejected solved pose {np.round(sol[0], 3).tolist()} '
                                           f'(outside field or bearing rms {math.degrees(sol[2]):.1f} deg)')
            return False
        if sol is None:
            return False
        pose, cov, _ = sol
        ctl.loc.reset(pose, cov + np.diag([1e-4, 1e-4, math.radians(1) ** 2]))
        for f in ctl.still_frames:                   # robot stood still: no motion between
            ctl.loc.update_frame(f)
        ctl.log_event(t, 'relocalize', f'solved pose {np.round(ctl.loc.x, 3).tolist()} from '
                                       f'{len(frame)} tags, std {ctl.loc.std.round(3).tolist()}')
        return True

    def step(self, t):
        ctl = self.ctl
        thr = self.c['reloc_reject_streak']
        if self.phase is None:
            # Right after a turn the heading is uncertain by design; the
            # post-turn look (settle + observe) gets the first chance to fix it,
            # unless the gate is already rejecting what the camera sees.
            if ctl.turning or not self.lost():
                return None
            if t < ctl.look_until and ctl.loc.rejected_streak < thr:
                return None
            self.count += 1
            self.steps = 0
            self.looks = 0
            cov = ctl.coverage
            cov.reloc_on_leg += 1
            limit = (self.c.get('reloc_skip_shift_after', 99) if cov.i < len(cov.legs)
                     and cov.leg.kind == 'shift' else self.c.get('reloc_skip_leg_after', 99))
            if cov.reloc_on_leg >= limit:
                cov.skip_pending = True
            ctl.log_event(t, 'relocalize', f'std {ctl.loc.std.round(3).tolist()}, '
                                           f'rejected {ctl.loc.rejected_streak}')
            self.start_look(t)
            return Command('stop', source=self.name)
        if ctl.turning:
            return Command('hold', source=self.name)
        if self.phase == 'turn':                     # a search turn just finished
            self.start_look(t)
        if t < self.until:
            return Command('stop', source=self.name)
        saw_tags = bool(ctl.still_frames)
        ctl.post_turn_check(t)
        solved = self.try_solve(t)
        if not self.lost(0.7) or (solved and not self.lost()):
            self.phase = None
            return None
        if saw_tags and self.looks < 2:              # tags in view: look again, do not turn
            self.looks += 1
            self.start_look(t)
            return Command('stop', source=self.name)
        if saw_tags and ctl.loc.rejected_streak == 0 and not self.lost():
            self.phase = None                        # consistent, only a bit uncertain
            return None
        if self.steps >= self.c['reloc_max_steps']:
            ctl.fault = 'lost'
            return Command('stop', source=self.name)
        self.steps += 1
        self.looks = 0
        self.phase = 'turn'
        return Command('turn', angle=math.radians(self.c['reloc_step_deg']), source=self.name)


class Coverage(Behavior):
    name = 'COVERAGE'

    def __init__(self, ctl):
        super().__init__(ctl)
        self.legs = ctl.legs
        self.i = 0
        self.phase = 'align'
        self.tries = 0
        self.reloc_on_leg = 0
        self.skip_pending = False

    @property
    def leg(self):
        return self.legs[self.i]

    def errors(self):
        """(progress along leg, cross-track (+ = left), desired heading, heading error)."""
        leg, (x, y, th) = self.leg, self.ctl.loc.x
        u = (leg.b - leg.a) / max(leg.length, 1e-9)
        p = np.array([x, y]) - leg.a
        s = float(p @ u)
        e_ct = float(p @ np.array([-u[1], u[0]]))
        th_des = leg.heading - math.atan(self.c['k_crosstrack'] * e_ct)
        return s, e_ct, th_des, wrap_angle(th_des - th)

    def next_leg(self, t):
        self.i += 1
        self.phase, self.tries = 'align', 0
        self.reloc_on_leg = 0
        self.skip_pending = False
        self.ctl.last_progress_t = t
        if self.i >= len(self.legs):
            self.ctl.coverage_done = True
            self.ctl.log_event(t, 'coverage', 'all legs done')

    def step(self, t):
        ctl = self.ctl
        if ctl.coverage_done:
            return None
        if ctl.turning:
            return Command('hold', source=self.name)
        if self.skip_pending:
            # Relocalize keeps firing on this leg (e.g. a short shift that faces a
            # wall with no tag in view): give it up; the next row's cross-track
            # feedback brings the robot onto the row line.
            ctl.log_event(t, 'skip_leg', f'leg {self.i} ({self.leg.kind}) skipped after '
                                         f'{self.reloc_on_leg} relocalizations')
            self.next_leg(t)
            if ctl.coverage_done:
                return None
        s, e_ct, th_des, eh = self.errors()
        if s >= self.leg.length - 0.005:
            self.next_leg(t)
            return Command('stop', source=self.name)
        if self.phase == 'settle':
            if t < self.until or (t < self.until_max and ctl.frames_since_stop == 0):
                return Command('stop', source=self.name)
            ctl.post_turn_check(t)
            self.phase = 'align'
        if self.phase == 'align':
            tol = math.radians(self.c['align_tol_deg'])
            if abs(eh) > tol and self.tries < self.c['max_align_tries']:
                self.tries += 1
                if abs(eh) < math.radians(self.c['min_turn_deg']):
                    self.phase = 'drive'
                else:
                    step = math.radians(self.c.get('max_turn_step_deg', 180.0))
                    if abs(eh) > step:          # long spins overshoot: turn in steps,
                        self.tries -= 1         # look at the tags after each one
                    self.phase = 'settle_after_turn'
                    return Command('turn', angle=max(-step, min(step, eh)), source=self.name)
            else:
                self.phase = 'drive'
        if self.phase == 'settle_after_turn':      # the turn has finished
            self.phase = 'settle'
            self.until = t + self.c['settle_s']
            self.until_max = self.until + self.c['observe_s']
            ctl.mark_stopped(t)
            return Command('stop', source=self.name)
        # drive
        if abs(eh) > math.radians(self.c['realign_deg']):
            self.phase, self.tries = 'align', 0
            return Command('stop', source=self.name)
        w = max(-self.c['max_omega_drive'], min(self.c['max_omega_drive'], self.c['k_heading'] * eh))
        v = self.c['drive_speed_m_s'] * max(0.3, math.cos(eh))
        return Command('drive', v=v, omega=w, source=self.name)


class Controller:
    def __init__(self, cfg, start_pose=None, plan=None, t0=0.0):
        self.cfg = cfg
        self.side = cfg['field']['side_m']
        self.plan = plan or plan_coverage(cfg)
        self.region = self.plan.region
        self.legs = make_legs(self.plan)
        if start_pose is None:
            start_pose = (*self.legs[0].a, self.legs[0].heading)
        lm = {k: (v['x'], v['y']) for k, v in cfg['landmarks']['tags'].items()}
        self.loc = Localizer(lm, cfg['localization'], pose=start_pose)
        self.lc = cfg['localization']
        self.c = cfg['control']
        self.hist = MotionHistory()
        self.t0 = self.t_last = t0
        self.last_cmd = Command('stop')
        self.turning = False
        self.turn_end_t = None
        self.accept_after = -math.inf
        self.look_until = -math.inf
        self.last_progress_t = t0
        self.spin_gain = {True: self.c.get('initial_spin_gain_ccw', 1.0),
                          False: self.c.get('initial_spin_gain_cw', 1.0)}
        self.gain_alpha = self.c.get('spin_gain_alpha', 0.6)
        self.turn_check = {}
        self.turn_check_armed = False
        self.frames_since_stop = 0
        self.still_frames = []          # frames captured while standing still
        self.coverage_done = False
        self.fault = None
        self.finished = None
        self.events = []
        self.n_frames = self.n_used = 0
        self.behaviors = [Stop(self), Boundary(self), Relocalize(self), Coverage(self)]
        self.coverage = self.behaviors[-1]
        self.active = ''

    # ---------------------------------------------------------------- helpers
    def log_event(self, t, kind, text):
        self.events.append((round(t - self.t0, 3), kind, text))

    def mark_stopped(self, t):
        self.frames_since_stop = 0
        self.still_frames = []
        self.accept_after = max(self.accept_after, t + self.c['stamp_margin_s'] * 0.5)

    def post_turn_check(self, t):
        """After a turn, once the robot stands still and sees >= 2 tags: solve the
        pose from that frame alone. (a) Learn the spin gain actual/commanded per
        direction. (b) If the EKF heading is far from the solved heading, reset
        the EKF to the solution at once instead of waiting for the gate."""
        if not self.turn_check_armed:
            return
        frame = self.best_still_frame()
        if not frame or len(frame) < 2:
            return
        self.turn_check_armed = False
        sol = self.loc.solve_pose(frame, guess=self.loc.x)
        if sol is None or sol[2] > math.radians(3.0) or not (0 < sol[0][0] < self.side
                                                            and 0 < sol[0][1] < self.side):
            return
        pose, cov, _ = sol
        tc = self.turn_check
        if tc['ok'] and abs(tc['cmd']) >= math.radians(15):
            ratio = wrap_angle(pose[2] - tc['yaw0']) / tc['cmd']
            if 0.4 < ratio < 2.5:
                ccw = tc['cmd'] > 0
                g = self.spin_gain[ccw]
                self.spin_gain[ccw] = (1 - self.gain_alpha) * g + self.gain_alpha * ratio
                self.log_event(t, 'spin_gain', f"{'CCW' if ccw else 'CW'} turn {math.degrees(tc['cmd']):+.1f} "
                                               f"deg commanded -> {math.degrees(wrap_angle(pose[2] - tc['yaw0'])):+.1f} "
                                               f"deg; gain {g:.2f} -> {self.spin_gain[ccw]:.2f}")
        err = wrap_angle(pose[2] - self.loc.x[2])
        if abs(err) > 3 * self.loc.std[2] + math.radians(2):
            self.loc.reset(pose, cov + np.diag([1e-4, 1e-4, math.radians(1) ** 2]))
            for f in self.still_frames:
                self.loc.update_frame(f)
            self.log_event(t, 'post_turn_reset', f'heading off by {math.degrees(err):+.1f} deg; '
                                                 f'pose {np.round(self.loc.x, 3).tolist()}')

    def best_still_frame(self):
        return max(self.still_frames, key=len) if self.still_frames else None

    # ----------------------------------------------------------------- inputs
    def on_frame(self, t_now, t_capture, observations):
        """observations: list of (tag_id, range, bearing) in the robot frame,
        from an image captured at t_capture (already filtered for range/view)."""
        self.n_frames += 1
        if t_now - t_capture > self.lc['max_image_age_s'] or t_capture < self.accept_after:
            return {}
        if self.turning or self.hist.turned_between(t_capture, t_now):
            return {}
        obs = [o for o in observations if int(o[0]) in self.loc.landmarks]
        if not obs:
            return {}
        self.predict_to(t_now)
        back = self.hist.motion_between(t_capture, t_now)
        v, w = (self.last_cmd.v, self.last_cmd.omega) if self.last_cmd.kind == 'drive' else (0.0, 0.0)
        st = self.lc['latency_std_s']
        extra = None
        if v or w:
            extra = [np.diag([(st * v * abs(math.cos(b))) ** 2,
                              (st * (v * abs(math.sin(b)) / max(r, 0.2) + abs(w))) ** 2])
                     for _, r, b in obs]
        res = {}
        for k, (tid, r, b) in enumerate(obs):
            res[tid] = self.loc.update(tid, r, b, back, None if extra is None else extra[k])
        if any(s == 'updated' for s in res.values()):
            self.n_used += 1
        if self.last_cmd.kind in ('stop', 'hold') and not self.turning:
            self.frames_since_stop += 1
            self.still_frames.append(obs)
        return res

    def on_turn_done(self, t, angle=None):
        """The runner finished the in-place rotation of the last 'turn' command.
        The EKF predicts the rotation that was WANTED (commanded x learned gain)."""
        angle = self.pending_angle
        self.hist.add(self.turn_start_t, t, 0.0, angle / max(t - self.turn_start_t, 1e-3))
        self.loc.predict(0.0, angle)
        self.turn_check_armed = True
        self.loc.end_turn()
        self.turning = False
        self.t_last = t
        self.accept_after = t + self.c['stamp_margin_s']
        self.look_until = t + self.c['settle_s'] + self.c['observe_s'] + 0.1
        self.frames_since_stop = 0
        self.still_frames = []

    def predict_to(self, t):
        if self.last_cmd.kind == 'drive' and t > self.t_last:
            dt = t - self.t_last
            self.loc.predict(self.last_cmd.v * dt, self.last_cmd.omega * dt)
            self.hist.add(self.t_last, t, self.last_cmd.v, self.last_cmd.omega)
        if not self.turning:
            self.t_last = max(self.t_last, t)

    # ------------------------------------------------------------------- tick
    def tick(self, t):
        self.predict_to(t)
        cmd = Command('stop')
        for b in self.behaviors:
            out = b.step(t)
            if out is not None:
                cmd, self.active = out, b.name
                break
        if cmd.kind == 'turn':
            if abs(cmd.angle) < 1e-6:
                cmd = Command('stop', source=cmd.source)
            else:
                # cmd.angle is the rotation we WANT; the rover is told angle / gain,
                # where gain = (actual / commanded) learned from earlier turns.
                desired = cmd.angle
                gain = self.spin_gain[desired > 0]
                cmd.angle = desired / gain
                self.turning = True
                self.turn_start_t = t
                self.pending_angle = desired          # what the EKF predicts
                self.turn_check = {'yaw0': float(self.loc.x[2]), 'cmd': cmd.angle,
                                   'ok': self.loc.std[2] < math.radians(4)
                                   and self.loc.rejected_streak == 0}
        if cmd.kind != 'hold':
            self.last_cmd = cmd
        return cmd

    def turn_duration(self, angle):
        return abs(angle) / math.radians(self.c['spin_rate_deg_s'])

    def status(self):
        return {'behavior': self.active, 'leg': self.coverage.i,
                'leg_kind': self.coverage.leg.kind if self.coverage.i < len(self.legs) else 'done',
                'phase': self.coverage.phase}
