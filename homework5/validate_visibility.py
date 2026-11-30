#!/usr/bin/env python3
"""Check the HW5 camera visibility model against real HW3 detections.

For every camera frame that HW3 logged while the rover stood still, the robot
pose is taken from the HW3 EKF trajectory (SLAM frame -> world via the known
start pose). The model then predicts which HW3 tags are visible, and this is
compared with what apriltag_ros actually detected. Runs without ROS:

  python3 homework5/validate_visibility.py
"""
import copy
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from visibility import VisibilityModel, load_config

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'homework3' / 'output' / 'runs'
STILL = {'INIT', 'OBSERVE', 'HOLD'}
WALL_FACING = {'x=0': '+x', 'x=2.44': '-x', 'y=0': '+y', 'y=2.44': '-y'}


def hw3_model(cfg):
    gt = yaml.safe_load((ROOT / 'homework3' / 'config' / 'ground_truth.yaml').read_text())
    c = copy.deepcopy(cfg)
    c['field']['side_m'] = gt['field_side_m']
    c['landmarks']['tags'] = {tid: {'x': t['x'], 'y': t['y'], 'facing': WALL_FACING[t['wall']]}
                              for tid, t in gt['tags'].items()}
    return VisibilityModel(c), gt['start_poses']


def load_run(run_dir):
    traj = [r for r in csv.DictReader(open(run_dir / 'trajectory.csv'))]
    t = np.array([float(r['t_s']) for r in traj])
    pose = np.array([[float(r['x_m']), float(r['y_m']), math.radians(float(r['yaw_deg']))]
                     for r in traj])
    frames = defaultdict(lambda: {'t': None, 'phase': None, 'tags': set()})
    for r in csv.DictReader(open(run_dir / 'observations.csv')):
        f = frames[int(r['frame'])]
        f['t'], f['phase'] = float(r['t_s']), r['phase']
        f['tags'].add(int(r['tag_id']))
    return t, pose, frames


def main():
    model, starts = hw3_model(load_config())
    ids = list(model.ids)
    tp = fn = fp = 0
    near_edge = defaultdict(lambda: [0, 0])      # |bearing| bin -> [predicted, detected]
    for run in ('square_final', 'octagon_final'):
        run_dir = RUNS / run
        if not run_dir.exists():
            continue
        s = starts['square' if run.startswith('square') else 'octagon']
        sx, sy, syaw = s['x'], s['y'], math.radians(s['yaw_deg'])
        t, pose, frames = load_run(run_dir)
        for f in frames.values():
            if f['phase'] not in STILL:
                continue
            k = int(np.clip(np.searchsorted(t, f['t']), 0, len(t) - 1))
            x, y, yaw = pose[k]
            wx = sx + math.cos(syaw) * x - math.sin(syaw) * y
            wy = sy + math.sin(syaw) * x + math.cos(syaw) * y
            o = model.observe(np.array([wx]), np.array([wy]), np.array([yaw + syaw]))
            pred = {ids[j] for j in range(len(ids)) if o['visible'][0, j]}
            tp += len(pred & f['tags'])
            fn += len(f['tags'] - pred)
            fp += len(pred - f['tags'])
            for j, tid in enumerate(ids):
                if tid in pred:
                    b = int(min(abs(math.degrees(o['bearing'][0, j])), 44.9) // 5 * 5)
                    near_edge[b][0] += 1
                    near_edge[b][1] += tid in f['tags']
    print('Stationary HW3 frames, model prediction vs apriltag_ros detection:')
    print(f'  predicted & detected   {tp}')
    print(f'  detected, NOT predicted {fn}  (model too pessimistic)')
    print(f'  predicted, NOT detected {fp}  (model too optimistic)')
    if tp + fn:
        print(f'  recall {tp / (tp + fn):.3f}   precision {tp / max(tp + fp, 1):.3f}')
    print('  detection rate of predicted-visible tags by |bearing|:')
    for b in sorted(near_edge):
        n, d = near_edge[b]
        print(f'    {b:2d}-{b + 5:2d} deg: {d}/{n} = {d / n:.2f}')


if __name__ == '__main__':
    main()
