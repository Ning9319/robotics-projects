#!/usr/bin/env python3
"""HW5 step 6: closed-loop 2D simulation of the coverage robot.

The SAME Controller (behaviors + EKF) that runs on the rover is driven by:
  * a true rover whose motion errors come from HW3 field data (config
    `simulation`): it drives short, drifts, steers with a gain error, and its
    in-place turns over/under-rotate (differently CW and CCW) and shift the
    pivot point;
  * a camera that reports the tags the visibility model says are in view from
    the TRUE pose, with HW3 noise, dropouts, ~10 Hz and lognormal latency.
Wall contact is checked on the true footprint (the controller never sees it).

  python3 homework5/simulator.py                 # one run, figures in output/sim/run_seed0
  python3 homework5/simulator.py --runs 20       # Monte Carlo summary
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from controller import Controller
from coverage import CoverageGrid, wrap
from coverage_planner import plan_coverage
from visibility import VisibilityModel, load_config

HERE = Path(__file__).resolve().parent


class TrueRover:
    def __init__(self, cfg, pose, rng):
        s = cfg['simulation']
        self.s, self.rng = s, rng
        self.x = np.array(pose, float)
        self.speed_scale = s['speed_scale'] + rng.normal(0, s['speed_scale_std'])
        self.drift = math.radians(s['drift_deg_per_m']) * rng.choice([-1.0, 1.0])
        self.steer_gain = s['steer_gain'] + rng.normal(0, s['steer_gain_std'])
        self.turn = None

    def drive(self, v, omega, dt):
        s, rng = self.s, self.rng
        d = v * self.speed_scale * dt
        a = (omega * self.steer_gain + self.drift * v * self.speed_scale) * dt
        a += rng.normal(0, math.radians(s['heading_noise_deg_per_sqrt_m']) * math.sqrt(abs(d)))
        lat = rng.normal(0, s['lateral_noise_m_per_sqrt_m'] * math.sqrt(abs(d)))
        mid = self.x[2] + a / 2
        self.x[0] += d * math.cos(mid) - lat * math.sin(mid)
        self.x[1] += d * math.sin(mid) + lat * math.cos(mid)
        self.x[2] = wrap(self.x[2] + a)

    def start_turn(self, angle, duration):
        s, rng = self.s, self.rng
        if angle > 0:
            extra = rng.normal(s['ccw_turn_extra_deg'], s['ccw_turn_extra_std_deg'])
        else:
            extra = rng.normal(s['cw_turn_extra_deg'], s['cw_turn_extra_std_deg'])
        gain = s.get('spin_gain_ccw', 1.0) if angle > 0 else s.get('spin_gain_cw', 1.0)
        actual = angle * gain * (1 + rng.normal(0, s['turn_scale_std'])) + math.radians(extra)
        over = s.get('long_spin_extra_deg_s', 0.0) * max(0.0, duration - s.get('long_spin_onset_s', 0.0))
        actual += math.copysign(math.radians(over), angle)
        self.turn = {'rate': actual / duration, 'left': duration, 'angle': angle}

    def step_turn(self, dt):
        """Advance an in-place turn; returns True when it has just finished."""
        h = min(dt, self.turn['left'])
        self.x[2] = wrap(self.x[2] + self.turn['rate'] * h)
        self.turn['left'] -= h
        if self.turn['left'] <= 1e-9:
            self.x[:2] += self.rng.normal(0, self.s['turn_pos_std_m'], 2)
            self.turn = None
            return True
        return False

    def corners(self, length, width):
        c, s = math.cos(self.x[2]), math.sin(self.x[2])
        pts = []
        for du, dv in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            u, v = du * length / 2, dv * width / 2
            pts.append((self.x[0] + c * u - s * v, self.x[1] + s * u + c * v))
        return pts


class Camera:
    def __init__(self, cfg, rng):
        s = cfg['simulation']
        self.s, self.rng = s, rng
        self.vis = VisibilityModel(cfg)
        self.ids = list(self.vis.ids)
        self.period = 1.0 / s['frame_rate_hz']
        self.mu = math.log(s['latency_median_s'])
        self.sigma = math.log(s['latency_p95_s'] / s['latency_median_s']) / 1.645
        self.next_t = 0.0
        self.queue = []                      # (arrival, stamp, obs)

    def capture(self, t, pose):
        if t + 1e-9 < self.next_t:
            return
        self.next_t = t + self.period
        s, rng = self.s, self.rng
        o = self.vis.observe(np.array([pose[0]]), np.array([pose[1]]), np.array([pose[2]]))
        obs = []
        for j, tid in enumerate(self.ids):
            if o['visible'][0, j] and rng.random() > s['dropout']:
                r = o['range'][0, j]
                obs.append((tid, r + rng.normal(0, s['range_std_base_m'] + s['range_std_per_m'] * r),
                            o['bearing'][0, j] + math.radians(s['bearing_bias_deg'])
                            + rng.normal(0, math.radians(s['bearing_std_deg']))))
        if obs:
            arrival = t + rng.lognormal(self.mu, self.sigma)
            stamp = t + rng.normal(0, s['timestamp_noise_s'])
            self.queue.append((arrival, stamp, obs))

    def deliver(self, t):
        ready = sorted([q for q in self.queue if q[0] <= t])
        self.queue = [q for q in self.queue if q[0] > t]
        return ready


def simulate(cfg, seed=0, plan=None, record=True):
    rng = np.random.default_rng(seed)
    plan = plan or plan_coverage(cfg)
    ctl = Controller(cfg, plan=plan)
    true_start = np.array(ctl.loc.x) + np.array([rng.normal(0, 0.01), rng.normal(0, 0.01),
                                                 rng.normal(0, math.radians(1.0))])
    rover, cam = TrueRover(cfg, true_start, rng), Camera(cfg, rng)
    dt = 1.0 / cfg['control']['tick_hz']
    L, W = cfg['robot']['length_m'], cfg['robot']['width_m']
    side = cfg['field']['side_m']
    rows, t, contacts = [], 0.0, 0
    cmd = None
    max_t = cfg['control']['max_run_s'] + 5
    while t < max_t:
        cam.capture(t, rover.x)
        for arrival, stamp, obs in cam.deliver(t):
            ctl.on_frame(arrival, stamp, obs)
        cmd = ctl.tick(t)
        if cmd.kind == 'turn':
            rover.start_turn(cmd.angle, ctl.turn_duration(cmd.angle))
        turn_done = False
        if rover.turn is not None:
            turn_done = rover.step_turn(dt)
        elif cmd.kind == 'drive':
            rover.drive(cmd.v, cmd.omega, dt)
        t += dt
        if turn_done:
            ctl.on_turn_done(t, ctl.pending_angle)
        if any(not (0 <= px <= side and 0 <= py <= side) for px, py in rover.corners(L, W)):
            contacts += 1
        if record:
            e = ctl.loc.x
            rows.append((round(t, 3), *rover.x, *e, *ctl.loc.std, ctl.active, ctl.coverage.i,
                         cmd.kind, cmd.v, cmd.omega))
        if ctl.finished:
            break
    return ctl, rows, contacts, plan


def leg_errors(rows, ctl):
    """Max |true cross-track| from the planned row while the robot is on row legs."""
    worst, vals = 0.0, []
    for r in rows:
        i = r[11]
        if i >= len(ctl.legs) or ctl.legs[i].kind != 'row' or r[10] != 'COVERAGE':
            continue
        leg = ctl.legs[i]
        u = (leg.b - leg.a) / leg.length
        p = np.array(r[1:3]) - leg.a
        s = p @ u
        if 0 <= s <= leg.length:
            vals.append(abs(p @ np.array([-u[1], u[0]])))
    return (max(vals) if vals else float('nan'),
            float(np.percentile(vals, 99)) if vals else float('nan'))


def summarize(cfg, ctl, rows, contacts, plan, seed):
    side = cfg['field']['side_m']
    grid = CoverageGrid(side, 0.01)
    grid.add_path([r[1:4] for r in rows], cfg['robot']['length_m'], cfg['coverage']['swath_m'])
    true_xy = np.array([r[1:3] for r in rows])
    est_xy = np.array([r[4:6] for r in rows])
    err = np.linalg.norm(true_xy - est_xy, axis=1)
    e_max, e_99 = leg_errors(rows, ctl)
    beh = [b for b in ctl.behaviors]
    return {
        'seed': seed, 'finished': ctl.finished, 'time_s': rows[-1][0] if rows else 0,
        'legs_done': ctl.coverage.i, 'legs_total': len(ctl.legs),
        'coverage_guaranteed_rect_pct': round(100 * grid.fraction(plan.guaranteed_rect), 2),
        'coverage_region_pct': round(100 * grid.fraction(plan.region), 2),
        'coverage_field_pct': round(100 * grid.fraction(), 2),
        'max_row_crosstrack_m': round(e_max, 4), 'p99_row_crosstrack_m': round(e_99, 4),
        'max_estimate_error_m': round(float(err.max()), 4),
        'mean_estimate_error_m': round(float(err.mean()), 4),
        'relocalize_events': beh[2].count, 'boundary_events': beh[1].count,
        'wall_contact_ticks': contacts,
        'frames_used_pct': round(100 * ctl.n_used / max(ctl.n_frames, 1), 1),
    }, grid


def draw(cfg, rows, grid, plan, summary, out_png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    side = cfg['field']['side_m']
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.8))
    ax = axes[0]
    ax.imshow(np.where(grid.covered, 1.0, np.nan), origin='lower', extent=(0, side, 0, side),
              cmap='Blues', vmin=0, vmax=2, alpha=0.55)
    ax.add_patch(Rectangle((0, 0), side, side, fill=False, lw=2, color='k'))
    gx0, gx1, gy0, gy1 = plan.guaranteed_rect
    ax.add_patch(Rectangle((gx0, gy0), gx1 - gx0, gy1 - gy0, fill=False, lw=1.3, color='tab:green',
                           label='guaranteed area'))
    x0, x1, y0, y1 = plan.region
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls='--', lw=1.2,
                           color='tab:orange', label='virtual boundary'))
    R = np.array([r[1:7] for r in rows], float)
    ax.plot(R[:, 0], R[:, 1], '-', color='k', lw=0.6, label='true path')
    ax.plot(R[:, 3], R[:, 4], '-', color='tab:red', lw=0.5, alpha=0.7, label='estimated path')
    for tid, tg in cfg['landmarks']['tags'].items():
        ax.plot(tg['x'], tg['y'], 's', color='orange', ms=6)
    ax.set_aspect('equal')
    ax.set_xlim(-0.1, side + 0.1)
    ax.set_ylim(-0.1, side + 0.1)
    ax.set_title(f"simulated run (seed {summary['seed']}): {summary['finished']}, "
                 f"{summary['time_s'] / 60:.1f} min\ncoverage: guaranteed area "
                 f"{summary['coverage_guaranteed_rect_pct']}%, field {summary['coverage_field_pct']}%",
                 fontsize=10)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.06), ncol=4, fontsize=8)

    ax = axes[1]
    t = np.array([r[0] for r in rows])
    err = np.linalg.norm(R[:, :2] - R[:, 3:5], axis=1)
    ax.plot(t, 100 * err, lw=0.7, label='|estimate - truth| (cm)')
    std = np.array([max(r[7], r[8]) for r in rows])
    ax.plot(t, 100 * 2 * std, lw=0.7, label='2 sigma (cm)')
    names = ['COVERAGE', 'RELOCALIZE', 'BOUNDARY', 'STOP']
    for k, n in enumerate(names[1:], 1):
        m = np.array([r[10] == n for r in rows])
        if m.any():
            ax.scatter(t[m], np.full(m.sum(), -0.5 * k), s=3, label=f'{n} active')
    ax.set_xlabel('time (s)')
    ax.set_ylabel('cm')
    ax.legend(fontsize=8)
    ax.set_title('localization error vs. filter uncertainty', fontsize=10)
    fig.savefig(out_png, dpi=120, bbox_inches='tight')
    plt.close(fig)


def write_run(cfg, seed, out_dir):
    ctl, rows, contacts, plan = simulate(cfg, seed)
    summary, grid = summarize(cfg, ctl, rows, contacts, plan, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'trajectory.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t_s', 'x_true', 'y_true', 'yaw_true', 'x_est', 'y_est', 'yaw_est',
                    'std_x', 'std_y', 'std_yaw', 'behavior', 'leg', 'cmd', 'v', 'omega'])
        w.writerows(rows)
    (out_dir / 'summary.json').write_text(json.dumps({**summary, 'events': ctl.events}, indent=2))
    draw(cfg, rows, grid, plan, summary, out_dir / 'run.png')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=str(HERE / 'config.yaml'))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--runs', type=int, default=1, help='Monte Carlo runs (seeds seed..seed+runs-1)')
    p.add_argument('--out', default=str(HERE / 'output' / 'sim'))
    args = p.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out)
    if args.runs == 1:
        s = write_run(cfg, args.seed, out / f'run_seed{args.seed}')
        print(json.dumps(s, indent=2))
        return
    plan = plan_coverage(cfg)
    results = []
    for seed in range(args.seed, args.seed + args.runs):
        ctl, rows, contacts, _ = simulate(cfg, seed, plan)
        s, _ = summarize(cfg, ctl, rows, contacts, plan, seed)
        results.append(s)
        print(f"seed {seed:3d}: {s['finished']:>8s} {s['time_s']:6.1f} s  guaranteed "
              f"{s['coverage_guaranteed_rect_pct']:6.2f}%  field {s['coverage_field_pct']:5.1f}%  "
              f"max xtrack {100 * s['max_row_crosstrack_m']:4.1f} cm  max est err "
              f"{100 * s['max_estimate_error_m']:4.1f} cm  reloc {s['relocalize_events']}  "
              f"bound {s['boundary_events']}  wall {s['wall_contact_ticks']}", flush=True)
    keys = ['time_s', 'coverage_guaranteed_rect_pct', 'coverage_field_pct', 'max_row_crosstrack_m',
            'p99_row_crosstrack_m', 'max_estimate_error_m', 'relocalize_events', 'boundary_events',
            'wall_contact_ticks']
    agg = {k: {'mean': round(float(np.mean([r[k] for r in results])), 4),
               'min': round(float(np.min([r[k] for r in results])), 4),
               'max': round(float(np.max([r[k] for r in results])), 4)} for k in keys}
    agg['finished'] = {f: sum(r['finished'] == f for r in results) for f in {r['finished'] for r in results}}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'monte_carlo.json').write_text(json.dumps({'runs': results, 'aggregate': agg}, indent=2))
    print(json.dumps(agg, indent=2))


if __name__ == '__main__':
    main()
