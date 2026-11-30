#!/usr/bin/env python3
"""HW5 step 7: coverage of a recorded run (hw5_node.py log folder).

Sweeps the robot footprint (length x swath) along the logged trajectory and
reports the covered fraction of the guaranteed rectangle, of the virtual
region and of the whole field (overlaps counted once), plus a figure.

The rover log holds the EKF ESTIMATE. A ground-truth trajectory can be added
with --truth: a CSV with columns t_unix, x_m, y_m, yaw_deg (written by
sim_bridge_node.py; for the real rover it could come from tracking the
overhead video). Then the true coverage and the estimate error are reported too.

  python3 homework5/coverage_eval.py homework5/output/runs/<label>
  python3 homework5/coverage_eval.py homework5/output/runs/<label> --truth .../truth.csv
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from coverage import CoverageGrid
from coverage_planner import plan_coverage
from visibility import load_config

HERE = Path(__file__).resolve().parent


def read_run(run_dir):
    rows = [r for r in csv.DictReader(open(run_dir / 'trajectory.csv')) if r['phase'] == 'RUN']
    t = np.array([float(r['unix_s']) for r in rows])
    pose = np.array([[float(r['x_m']), float(r['y_m']), math.radians(float(r['yaw_deg']))]
                     for r in rows])
    return t, pose, rows


def read_truth(path):
    rows = list(csv.DictReader(open(path)))
    t = np.array([float(r['t_unix']) for r in rows])
    pose = np.array([[float(r['x_m']), float(r['y_m']), math.radians(float(r['yaw_deg']))]
                     for r in rows])
    return t, pose


def coverage(cfg, poses, rects, res=0.01):
    g = CoverageGrid(cfg['field']['side_m'], res)
    g.add_path(poses, cfg['robot']['length_m'], cfg['coverage']['swath_m'])
    return g, {name: round(100 * g.fraction(r), 2) for name, r in rects.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run_dir')
    p.add_argument('--truth', default=None)
    p.add_argument('--config', default=None, help='default: the config saved in the run folder')
    args = p.parse_args()
    run_dir = Path(args.run_dir)
    saved = json.loads((run_dir / 'config.json').read_text())
    cfg = load_config(args.config) if args.config else saved['config']
    plan = plan_coverage(cfg)
    rects = {'guaranteed_rect_pct': plan.guaranteed_rect, 'region_pct': plan.region, 'field_pct': None}
    t, est, _ = read_run(run_dir)
    if len(t) < 2:
        raise SystemExit('no RUN rows in trajectory.csv')
    g_est, cov_est = coverage(cfg, est, rects)
    out = {'run': run_dir.name, 'duration_s': round(float(t[-1] - t[0]), 1),
           'estimated_path_coverage': cov_est}
    g_true = None
    if args.truth:
        tt, truth = read_truth(args.truth)
        m = (tt >= t[0]) & (tt <= t[-1])
        g_true, cov_true = coverage(cfg, truth[m], rects)
        tx = np.interp(t, tt, truth[:, 0])
        ty = np.interp(t, tt, truth[:, 1])
        err = np.hypot(est[:, 0] - tx, est[:, 1] - ty)
        out.update({'true_path_coverage': cov_true,
                    'estimate_error_m': {'mean': round(float(err.mean()), 4),
                                         'p95': round(float(np.percentile(err, 95)), 4),
                                         'max': round(float(err.max()), 4)}})
    (run_dir / 'coverage_eval.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    side = cfg['field']['side_m']
    grids = [('estimated path', g_est, est)] + ([('true path', g_true, truth[m])] if g_true else [])
    fig, axes = plt.subplots(1, len(grids), figsize=(7 * len(grids), 7), squeeze=False)
    for ax, (name, g, path) in zip(axes[0], grids):
        ax.imshow(np.where(g.covered, 1.0, np.nan), origin='lower', extent=(0, side, 0, side),
                  cmap='Blues', vmin=0, vmax=2, alpha=0.55)
        ax.add_patch(Rectangle((0, 0), side, side, fill=False, lw=2, color='k'))
        gx0, gx1, gy0, gy1 = plan.guaranteed_rect
        ax.add_patch(Rectangle((gx0, gy0), gx1 - gx0, gy1 - gy0, fill=False, color='tab:green',
                               lw=1.3, label='guaranteed area'))
        x0, x1, y0, y1 = plan.region
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls='--', color='tab:orange',
                               lw=1.2, label='virtual boundary'))
        ax.plot(path[:, 0], path[:, 1], 'k-', lw=0.5, label=name)
        for tg in cfg['landmarks']['tags'].values():
            ax.plot(tg['x'], tg['y'], 's', color='orange', ms=6)
        c = out['estimated_path_coverage' if name.startswith('est') else 'true_path_coverage']
        ax.set_title(f'{run_dir.name}: {name}\nguaranteed area {c["guaranteed_rect_pct"]}%, '
                     f'region {c["region_pct"]}%, field {c["field_pct"]}%', fontsize=10)
        ax.set_aspect('equal')
        ax.set_xlim(-0.1, side + 0.1)
        ax.set_ylim(-0.1, side + 0.1)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=3, fontsize=8)
    fig.savefig(run_dir / 'coverage.png', dpi=120, bbox_inches='tight')
    print(f'wrote {run_dir / "coverage.png"}')


if __name__ == '__main__':
    main()
