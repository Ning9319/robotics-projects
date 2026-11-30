#!/usr/bin/env python3
"""HW5 ROS 2 node: roomba-style coverage with AprilTag localization.

A thin ROS wrapper around the tested pure-Python modules:
  /tf (apriltag_ros)  -> tag_measurement.measure -> Controller.on_frame (EKF)
  timer (tick_hz)     -> Controller.tick -> Command -> MotorMap -> /motor_commands
The controller (controller.py: Stop > Boundary > Relocalize > Coverage) is the
same code that runs in simulator.py.

Needs on the rover: camera + image_proc rectify + apriltag_ros with
homework5/config/tags_hw5.yaml, and (with --drive) robot_control motor_control.

    python3 homework5/hw5_node.py                       # preview: localize only, never moves
    python3 homework5/hw5_node.py --drive --rows 2      # short test: first 2 rows only
    python3 homework5/hw5_node.py --drive --label full_run1

Phases: INIT (stand still, localize from tags; checks the start pose) ->
RUN (controller) -> DONE. Ctrl+C stops the motors. Logs go to
homework5/output/runs/<label>/ (console.log, trajectory.csv, observations.csv,
summary.json), which coverage_eval.py reads.
"""
import argparse
import copy
import csv
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
from tf2_msgs.msg import TFMessage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'homework3'))
from controller import Controller                   # noqa: E402
from coverage_planner import plan_coverage          # noqa: E402
from motor_map import MotorMap                      # noqa: E402
from tag_measurement import measure                 # noqa: E402  (HW3: /tf -> range, bearing, view)
from visibility import VisibilityModel, load_config  # noqa: E402

LOG_PERIOD_S = 0.1


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            if not s.closed:
                s.write(text)

    def flush(self):
        for s in self.streams:
            if not s.closed:
                s.flush()


def apply_overrides(cfg, args):
    cfg = copy.deepcopy(cfg)
    m, c = cfg['motor'], cfg['control']
    for key, val in (('trim', args.trim), ('drive_wheel_base_m', args.drive_wheel_base),
                     ('spin_offset_deg', args.spin_offset_deg), ('cw_offset_deg', args.cw_offset_deg)):
        if val is not None:
            m[key] = val
    if args.speed is not None:
        c['drive_speed_m_s'] = args.speed
    if args.max_run_s is not None:
        c['max_run_s'] = args.max_run_s
    return cfg


class HW5Node(Node):
    def __init__(self, args):
        super().__init__('hw5_coverage')
        self.args = args
        self.drive_enabled = args.drive
        self.cfg = apply_overrides(load_config(args.config), args)
        cfg = self.cfg
        self.motor = MotorMap(cfg['motor'])
        if args.speed_per_cmd is not None:
            self.motor.k = self.motor.model.speed_per_cmd = args.speed_per_cmd
        self.det = cfg['detection']
        self.bearing_offset = math.radians(cfg['motor']['bearing_offset_deg'])
        self.vis = VisibilityModel(cfg)

        plan = plan_coverage(cfg)
        if args.rows:
            plan = copy.deepcopy(plan)
            plan.waypoints = plan.waypoints[:2 * args.rows]
        self.plan = plan
        start = None
        if args.start:
            x, y, yaw = args.start
            start = (x, y, math.radians(yaw))
        self.ctl = Controller(cfg, start_pose=start, plan=plan, t0=time.time())
        self.start_pose = self.ctl.loc.pose

        self.phase = 'INIT'
        self.phase_until = time.time() + args.init_observe
        self.started = time.time()
        self.wheels = (0.0, 0.0)
        self.turn_end = None
        self.turn_timer = None
        self.turn_angle = 0.0
        self.finish_reason = None
        self.done = False
        self.last_log = 0.0
        self.last_print = 0.0
        self.init_frames = []
        self.tags_seen = defaultdict(int)

        self.motor_pub = self.create_publisher(Float32MultiArray, '/motor_commands', 10)
        self.create_subscription(TFMessage, '/tf', self.on_tf, 50)
        self.create_timer(1.0 / cfg['control']['tick_hz'], self.tick)

        name = args.label or f'coverage_{datetime.now():%Y%m%d_%H%M%S}'
        if not self.drive_enabled:
            name = 'preview_' + name
        self.run_dir = HERE / 'output' / 'runs' / name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.console = open(self.run_dir / 'console.log', 'w', encoding='utf-8')
        self.prev_stdout = sys.stdout
        self.tee = Tee(self.prev_stdout, self.console)
        sys.stdout = self.tee
        plan_info = {k: v for k, v in asdict(plan).items() if k != 'waypoints'}
        (self.run_dir / 'config.json').write_text(json.dumps(
            {'args': vars(args), 'config': cfg, 'plan': plan_info,
             'waypoints': plan.waypoints, 'hw1_model': vars(self.motor.model)}, indent=2, default=str))
        self.traj_file = open(self.run_dir / 'trajectory.csv', 'w', newline='', encoding='utf-8')
        self.traj = csv.writer(self.traj_file)
        self.traj.writerow(['t_s', 'unix_s', 'phase', 'behavior', 'leg', 'leg_kind', 'cov_phase', 'x_m', 'y_m',
                            'yaw_deg', 'std_x_m', 'std_y_m', 'std_yaw_deg', 'cmd', 'v', 'omega',
                            'left', 'right'])
        self.obs_file = open(self.run_dir / 'observations.csv', 'w', newline='', encoding='utf-8')
        self.obs = csv.writer(self.obs_file)
        self.obs.writerow(['t_s', 'image_age_s', 'tag_id', 'range_m', 'bearing_deg', 'view_deg',
                           'status'])

        m = self.motor.model
        print(f'HW1 model: speed_per_cmd {m.speed_per_cmd}, spin_cmd {m.spin_cmd}, trim {m.trim}, '
              f'CCW {math.degrees(m.spin_rate()):.0f} deg/s +{m.spin_offset} deg coast, '
              f'CW {math.degrees(m.spin_rate(True)):.0f} deg/s +{m.cw_offset} deg coast, '
              f'drive wheel base {self.motor.w_drive} m, max steer {self.motor.max_steer}', flush=True)
        print(f'Plan: {len(plan.waypoints) // 2} of {plan_coverage(cfg).n_rows} rows, spacing '
              f'{100 * plan.spacing_m:.1f} cm, region x {plan.region[0]:.2f}-{plan.region[1]:.2f} '
              f'y {plan.region[2]:.2f}-{plan.region[3]:.2f} m', flush=True)
        sx, sy, syaw = self.start_pose
        print(f'START POSE (place the robot here): x {sx:.3f} m, y {sy:.3f} m, '
              f'heading {math.degrees(syaw):.1f} deg', flush=True)
        print('MODE: DRIVE ENABLED' if self.drive_enabled else
              'MODE: PREVIEW (motors disabled, rover never moves)', flush=True)
        print(f'Logs: {self.run_dir}', flush=True)

    # ------------------------------------------------------------- helpers
    def elapsed(self):
        return time.time() - self.started

    def send(self, left, right):
        if not self.drive_enabled or self.done:
            left = right = 0.0
        msg = Float32MultiArray()
        msg.data = [float(left), float(right)]
        self.motor_pub.publish(msg)

    # -------------------------------------------------------------- camera
    def on_tf(self, message):
        now = time.time()
        frames = defaultdict(list)
        for tf in message.transforms:
            o = measure(tf)
            if o is not None:
                frames[o['stamp']].append(o)
        for stamp, obs in frames.items():
            used = []
            for o in obs:
                b = math.atan2(math.sin(o['bearing'] - self.bearing_offset),
                               math.cos(o['bearing'] - self.bearing_offset))
                status = 'ok'
                if o['range'] > self.det['max_range_m']:
                    status = 'too_far'
                elif o['view_deg'] > self.det['max_view_deg']:
                    status = 'too_oblique'
                elif o['tag_id'] not in self.ctl.loc.landmarks:
                    status = 'not_in_map'
                else:
                    used.append((o['tag_id'], o['range'], b))
                o['b'], o['status'] = b, status
            res = self.ctl.on_frame(now, stamp, used) if used else {}
            for o in obs:
                st = res.get(o['tag_id'], o['status'] if o['status'] != 'ok' else 'ignored')
                self.obs.writerow([f'{self.elapsed():.3f}', f'{now - stamp:.3f}', o['tag_id'],
                                   f'{o["range"]:.4f}', f'{math.degrees(o["b"]):.3f}',
                                   f'{o["view_deg"]:.1f}', st])
                self.tags_seen[o['tag_id']] += 1
            if self.phase == 'INIT' and used:
                self.init_frames.append(used)

    # ---------------------------------------------------------------- loop
    def tick(self):
        now = time.time()
        if self.done:
            self.send(0, 0)
            return
        if self.phase == 'INIT':
            self.tick_init(now)
        elif self.phase == 'RUN':
            self.tick_run(now)
        self.log_state(now)

    def tick_init(self, now):
        self.send(0, 0)
        if now - self.last_print > 2.0:
            self.last_print = now
            self.print_pose('PREVIEW' if not self.drive_enabled else 'INIT')
        if not self.drive_enabled or now < self.phase_until:
            return
        loc = self.ctl.loc
        ok = (loc.n_updates > 0 and loc.position_std_max() < 0.03
              and loc.std[2] < math.radians(3))
        best = max(self.init_frames, key=len) if self.init_frames else None
        if best and len(best) >= 2:
            sol = loc.solve_pose(best, guess=loc.pose)
            if sol is not None:
                d = np.linalg.norm(sol[0][:2] - self.start_pose[:2])
                dyaw = math.degrees(abs(math.atan2(math.sin(sol[0][2] - self.start_pose[2]),
                                                   math.cos(sol[0][2] - self.start_pose[2]))))
                print(f'Tags alone put the robot {100 * d:.1f} cm / {dyaw:.1f} deg from the '
                      f'planned start pose', flush=True)
                if self.args.init_from_tags:
                    loc.reset(sol[0], sol[1] + np.diag([1e-4, 1e-4, math.radians(1) ** 2]))
                    for f in self.init_frames:          # robot stood still: fuse them all
                        loc.update_frame(f)
                    ok = loc.position_std_max() < 0.03 and loc.std[2] < math.radians(3)
                elif d > 0.10 or dyaw > 10:
                    print('WAITING: robot is not at the start pose (move it, or use '
                          '--init-from-tags)', flush=True)
                    ok = False
        if self.motor_pub.get_subscription_count() == 0:
            print('WAITING: motor_control is not connected', flush=True)
            ok = False
        if not ok:
            print('WAITING: start pose not confirmed by tags yet', flush=True)
            self.phase_until = now + self.args.init_observe
            self.init_frames = []
            return
        self.print_pose('START')
        self.ctl.t0 = self.ctl.t_last = self.ctl.last_progress_t = now
        self.phase = 'RUN'
        self.run_started = now

    def tick_run(self, now):
        if self.motor_pub.get_subscription_count() == 0:
            self.finish('motor node disconnected')
            return
        if self.turn_end is not None and now >= self.turn_end + 0.05:
            self.end_turn()                 # fallback if the one-shot timer was late
        cmd = self.ctl.tick(now)
        if cmd.kind == 'turn':
            left, right, dur = self.motor.spin(cmd.angle)
            self.turn_end, self.turn_angle = now + dur, cmd.angle
            self.wheels = (left, right)
            # A one-shot timer ends the spin on time. Waiting for the next tick
            # would add 0-50 ms of spinning, i.e. up to 6.6 deg at 132 deg/s (CW).
            self.turn_timer = self.create_timer(dur, self.end_turn)
            print(f'[{now - self.run_started:6.1f}s] {cmd.source}: turn {math.degrees(self.ctl.pending_angle):+.1f} '
                  f'deg (commanded {math.degrees(cmd.angle):+.1f} deg, {dur:.2f} s)', flush=True)
        elif cmd.kind == 'hold':
            if self.turn_end is None:
                self.wheels = (0.0, 0.0)
        elif cmd.kind == 'drive':
            left, right, w = self.motor.drive(cmd.v, cmd.omega)
            cmd.omega = w                   # the EKF predicts what was actually commanded
            self.wheels = (left, right)
        else:
            self.wheels = (0.0, 0.0)
        self.send(*self.wheels)
        if self.ctl.events and self.ctl.events[-1] is not getattr(self, '_last_event', None):
            self._last_event = self.ctl.events[-1]
            print(f'EVENT {self._last_event}', flush=True)
        if self.ctl.finished:
            self.finish(self.ctl.finished)

    def end_turn(self):
        if self.turn_timer is not None:
            self.turn_timer.cancel()
            self.destroy_timer(self.turn_timer)
            self.turn_timer = None
        if self.turn_end is None:
            return
        self.wheels = (0.0, 0.0)
        self.send(0, 0)
        self.ctl.on_turn_done(time.time(), self.turn_angle)
        self.turn_end = None

    # -------------------------------------------------------------- output
    def print_pose(self, title):
        loc = self.ctl.loc
        x, y, yaw = loc.pose
        sx, sy, syaw = loc.std
        o = self.vis.observe(np.array([x]), np.array([y]), np.array([yaw]))
        predicted = sorted(int(t) for t, v in zip(self.vis.ids, o['visible'][0]) if v)
        recent = sorted(self.tags_seen)
        print(f'{title}: ({x:.3f}, {y:.3f}) m {math.degrees(yaw):+.1f} deg, std '
              f'({100 * sx:.1f}, {100 * sy:.1f}) cm {math.degrees(syaw):.1f} deg, '
              f'{loc.n_updates} updates / {loc.n_rejected} rejected; tags seen {recent}, '
              f'visibility model predicts {predicted}', flush=True)
        self.tags_seen.clear()

    def log_state(self, now):
        if now - self.last_log < LOG_PERIOD_S:
            return
        self.last_log = now
        loc, st, cmd = self.ctl.loc, self.ctl.status(), self.ctl.last_cmd
        x, y, yaw = loc.pose
        sx, sy, syaw = loc.std
        self.traj.writerow([f'{self.elapsed():.3f}', f'{now:.3f}', self.phase, st['behavior'], st['leg'],
                            st['leg_kind'], st['phase'], f'{x:.4f}', f'{y:.4f}',
                            f'{math.degrees(yaw):.3f}', f'{sx:.4f}', f'{sy:.4f}',
                            f'{math.degrees(syaw):.3f}', cmd.kind, f'{cmd.v:.3f}',
                            f'{cmd.omega:.3f}', f'{self.wheels[0]:.3f}', f'{self.wheels[1]:.3f}'])

    def finish(self, reason):
        if self.done:
            return
        self.finish_reason = reason
        self.send(0, 0)
        self.done = True
        b = self.ctl.behaviors
        skipped = sum(1 for e in self.ctl.events if e[1] == 'skip_leg')
        run_s = time.time() - getattr(self, 'run_started', self.started)
        bar = '=' * 64
        msg = {'done': 'RUN COMPLETE: every leg of the coverage plan was driven',
               'stuck': 'STOPPED: no progress (stuck) -- see the events above',
               'lost': 'STOPPED: localization lost (no tags found while searching)',
               'timeout': 'STOPPED: max run time reached',
               'outside_field': 'STOPPED: estimate left the field'}.get(reason, f'STOPPED: {reason}')
        print(f'\n{bar}\n{msg}\n  result: {reason}   run time {run_s:.1f} s   legs '
              f'{self.ctl.coverage.i}/{len(self.ctl.legs)} ({skipped} skipped)\n'
              f'  relocalizations {b[2].count}, boundary events {b[1].count}, EKF updates '
              f'{self.ctl.loc.n_updates} / rejected {self.ctl.loc.n_rejected}\n'
              f'  spin gain learned: CCW {self.ctl.spin_gain[True]:.2f}, CW {self.ctl.spin_gain[False]:.2f}\n'
              f'{bar}', flush=True)

    def close(self):
        try:
            for _ in range(3):
                self.done = True
                self.send(0, 0)
                time.sleep(0.05)
        except Exception:
            pass
        b = self.ctl.behaviors
        summary = {'finished': self.finish_reason or 'interrupted', 'time_s': self.elapsed(),
                   'spin_gain': {'ccw': self.ctl.spin_gain[True], 'cw': self.ctl.spin_gain[False]},
                   'legs_done': self.ctl.coverage.i, 'legs_total': len(self.ctl.legs),
                   'relocalize_events': b[2].count, 'boundary_events': b[1].count,
                   'ekf_updates': self.ctl.loc.n_updates, 'ekf_rejected': self.ctl.loc.n_rejected,
                   'frames': self.ctl.n_frames, 'frames_used': self.ctl.n_used,
                   'events': self.ctl.events}
        (self.run_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
        self.traj_file.close()
        self.obs_file.close()
        print(f'Saved run to {self.run_dir}', flush=True)
        if sys.stdout is self.tee:
            sys.stdout = self.prev_stdout
        self.console.close()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--drive', action='store_true', help='enable motors (default: preview only)')
    p.add_argument('--config', default=str(HERE / 'config.yaml'))
    p.add_argument('--label', default=None, help='name of the run folder')
    p.add_argument('--rows', type=int, default=None, help='only the first N rows (short tests)')
    p.add_argument('--start', type=float, nargs=3, metavar=('X', 'Y', 'YAW_DEG'),
                   help='start pose (default: first row start of the plan)')
    p.add_argument('--init-observe', type=float, default=3.0, help='standing-still look at start (s)')
    p.add_argument('--init-from-tags', action='store_true',
                   help='start from the pose solved from >= 2 tags instead of the planned start')
    p.add_argument('--max-run-s', type=float, default=None)
    p.add_argument('--speed', type=float, default=None, help='override control.drive_speed_m_s')
    # motor calibration overrides (default: config.yaml motor block)
    p.add_argument('--speed-per-cmd', type=float, default=None)
    p.add_argument('--trim', type=float, default=None)
    p.add_argument('--drive-wheel-base', type=float, default=None)
    p.add_argument('--spin-offset-deg', type=float, default=None)
    p.add_argument('--cw-offset-deg', type=float, default=None)
    return p.parse_args(argv)


def main():
    args = parse_args()
    rclpy.init()
    node = HW5Node(args)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.02)
    except (KeyboardInterrupt, ExternalShutdownException):
        print('Interrupted -- stopping motors.', flush=True)
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
