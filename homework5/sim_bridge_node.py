#!/usr/bin/env python3
"""TEST ONLY: stands in for the rover + camera + apriltag_ros, so hw5_node.py
can be run end-to-end in the Docker ROS 2 environment without a robot.

  subscribes /motor_commands  -> simulated true rover (simulator.TrueRover,
                                 HW3 error model), via MotorMap.inverse
  publishes  /tf              -> camera_frame -> tag_N transforms, like
                                 apriltag_ros: tags visible from the TRUE pose,
                                 HW3 noise, ~10 Hz, header.stamp = capture
                                 time, published after the simulated latency

    python3 homework5/sim_bridge_node.py            # terminal 1
    python3 homework5/hw5_node.py --drive --rows 2  # terminal 2

The true trajectory is written to homework5/output/sim_bridge/<time>/truth.csv.
NEVER run this on the rover: it publishes fake tag detections.
"""
import argparse
import csv
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
from tf2_msgs.msg import TFMessage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'homework2'))
from check_localization import P_ROBOT_CAMERA, R_ROBOT_CAMERA  # noqa: E402  (HW2 extrinsics)
from controller import Controller                               # noqa: E402
from motor_map import MotorMap                                  # noqa: E402
from simulator import Camera, TrueRover                         # noqa: E402
from visibility import FACING, load_config                      # noqa: E402

STEP_S = 0.02


def quat_from_matrix(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return x, y, z, w


class SimBridge(Node):
    def __init__(self, args):
        super().__init__('hw5_sim_bridge')
        cfg = load_config(args.config)
        if args.spin_gain:
            cfg['simulation']['spin_gain_ccw'], cfg['simulation']['spin_gain_cw'] = args.spin_gain
        self.cfg = cfg
        self.rng = np.random.default_rng(args.seed)
        start = Controller(cfg).loc.pose          # planned start pose
        start += np.array([self.rng.normal(0, 0.01), self.rng.normal(0, 0.01),
                           self.rng.normal(0, math.radians(1.0))])
        self.rover = TrueRover(cfg, start, self.rng)
        self.cam = Camera(cfg, self.rng)
        self.motor = MotorMap(cfg['motor'])
        s = cfg['simulation']
        self.s = s
        self.tag_h = cfg['landmarks']['center_height_m']
        self.tags = {k: (np.array([v['x'], v['y']]), np.array(FACING[v['facing']], float))
                     for k, v in cfg['landmarks']['tags'].items()}
        self.wheels = (0.0, 0.0)
        self.spinning = None                       # (sign, scale) of the current spin
        self.t = time.time()
        self.create_subscription(Float32MultiArray, '/motor_commands', self.on_motor, 10)
        self.tf_pub = self.create_publisher(TFMessage, '/tf', 50)
        self.create_timer(STEP_S, self.step)
        out = HERE / 'output' / 'sim_bridge' / f'{datetime.now():%Y%m%d_%H%M%S}'
        out.mkdir(parents=True, exist_ok=True)
        self.truth_file = open(out / 'truth.csv', 'w', newline='')
        self.truth = csv.writer(self.truth_file)
        self.truth.writerow(['t_unix', 'x_m', 'y_m', 'yaw_deg', 'left', 'right'])
        print(f'SIM BRIDGE: true start {np.round(start, 3)}; truth log {out}', flush=True)

    def on_motor(self, msg):
        self.wheels = (float(msg.data[0]), float(msg.data[1]))

    def step(self):
        now = time.time()
        dt, self.t = now - self.t, now
        kind = self.motor.inverse(*self.wheels) if any(self.wheels) else ('stop',)
        r = self.rover
        if kind[0] == 'spin':
            if self.spinning is None:              # a new spin: draw its scale error
                gain = self.s.get('spin_gain_ccw', 1.0) if kind[1] > 0 else self.s.get('spin_gain_cw', 1.0)
                self.spinning = (np.sign(kind[1]), gain * (1 + self.rng.normal(0, self.s['turn_scale_std'])))
            r.x[2] = math.atan2(math.sin(r.x[2] + kind[1] * self.spinning[1] * dt),
                                math.cos(r.x[2] + kind[1] * self.spinning[1] * dt))
        else:
            if self.spinning is not None:          # spin ended: CW/CCW bias + pivot shift
                ccw = self.spinning[0] > 0
                extra = (self.rng.normal(self.s['ccw_turn_extra_deg'], self.s['ccw_turn_extra_std_deg'])
                         if ccw else self.rng.normal(self.s['cw_turn_extra_deg'], self.s['cw_turn_extra_std_deg']))
                r.x[2] += math.radians(extra)
                r.x[:2] += self.rng.normal(0, self.s['turn_pos_std_m'], 2)
                self.spinning = None
            if kind[0] == 'drive':
                r.drive(kind[1], kind[2], dt)
        self.truth.writerow([f'{now:.3f}', f'{r.x[0]:.4f}', f'{r.x[1]:.4f}',
                             f'{math.degrees(r.x[2]):.2f}', f'{self.wheels[0]:.3f}', f'{self.wheels[1]:.3f}'])
        self.cam.capture(now, r.x.copy())
        for arrival, stamp, obs in self.cam.deliver(now):
            self.publish(stamp, obs)

    def publish(self, stamp, obs):
        """(tag_id, range, bearing) in the robot frame -> apriltag_ros-like TF."""
        msg = TFMessage()
        yaw = self.rover.x[2]
        Rwr = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        for tid, rng, b in obs:
            p_robot = np.array([rng * math.cos(b), rng * math.sin(b), self.tag_h])
            p_cam = R_ROBOT_CAMERA.T @ (p_robot - P_ROBOT_CAMERA)
            n = np.array([*self.tags[tid][1], 0.0])
            z = -n                                 # tag z axis points into the wall
            x = np.cross(np.array([0, 0, 1.0]), z)
            y = np.cross(z, x)
            R_cam_tag = R_ROBOT_CAMERA.T @ Rwr.T @ np.column_stack((x, y, z))
            t = TransformStamped()
            t.header.stamp.sec = int(stamp)
            t.header.stamp.nanosec = int((stamp - int(stamp)) * 1e9)
            t.header.frame_id = 'camera_frame'
            t.child_frame_id = f'tag_{tid}'
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, p_cam)
            q = quat_from_matrix(R_cam_tag)
            t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
            msg.transforms.append(t)
        self.tf_pub.publish(msg)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=str(HERE / 'config.yaml'))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--spin-gain', type=float, nargs=2, metavar=('CCW', 'CW'), default=None,
                   help='true / modelled spin rate of the fake rover (e.g. 1.6 1.17)')
    args = p.parse_args()
    rclpy.init()
    node = SimBridge(args)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.truth_file.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
