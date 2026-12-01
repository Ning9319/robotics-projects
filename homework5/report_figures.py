#!/usr/bin/env python3
"""Figures and numbers for the HW5 report (reports/homework5/figures, numbers.json).

Everything is computed from config.yaml, the recorded rover logs in
output/runs/ and fresh simulations, so the report can be regenerated:

    python3 homework5/report_figures.py            # ~3 min (Monte Carlo)
    python3 homework5/report_figures.py --mc 0     # skip the Monte Carlo
"""
import argparse
import copy
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from coverage import CoverageGrid
from coverage_planner import plan_coverage, verify_guarantee
from simulator import simulate, summarize
from visibility import VisibilityModel, count_maps, load_config

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'reports' / 'homework5' / 'figures'
RUNS = HERE / 'output' / 'runs'
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'legend.fontsize': 7})


def legs_of(waypoints):
    legs = []
    for i in range(0, len(waypoints), 2):
        a = np.array([waypoints[i]['x'], waypoints[i]['y']])
        b = np.array([waypoints[i + 1]['x'], waypoints[i + 1]['y']])
        if legs:
            legs.append(('shift', legs[-1][2], a))
        legs.append(('row', a, b))
    return legs


def load_run(name):
    d = RUNS / name
    rows = [r for r in csv.DictReader(open(d / 'trajectory.csv')) if r['phase'] == 'RUN']
    cfg = json.loads((d / 'config.json').read_text())
    summ = json.loads((d / 'summary.json').read_text())
    obs = list(csv.DictReader(open(d / 'observations.csv')))
    return rows, cfg, summ, obs


def crosstrack(rows, legs):
    out = []                                    # (t, |cross-track|) while driving rows
    t0 = float(rows[0]['t_s'])
    for r in rows:
        i = int(r['leg'])
        if i >= len(legs) or legs[i][0] != 'row' or r['behavior'] != 'COVERAGE' or r['cmd'] != 'drive':
            continue
        _, a, b = legs[i]
        L = np.linalg.norm(b - a)
        u = (b - a) / L
        p = np.array([float(r['x_m']), float(r['y_m'])]) - a
        if 0 <= p @ u <= L:
            out.append((float(r['t_s']) - t0, abs(p @ np.array([-u[1], u[0]]))))
    return np.array(out)


def gain_events(summ):
    ev = []
    for e in summ['events']:
        if e[1] != 'spin_gain':
            continue
        m = re.match(r'(CCW|CW) turn ([+-][\d.]+) deg commanded -> ([+-][\d.]+) deg; '
                     r'gain ([\d.]+) -> ([\d.]+)', e[2])
        d, c, a, g0, g1 = m.groups()
        ev.append({'t': e[0], 'dir': d, 'cmd': float(c), 'act': float(a), 'g0': float(g0), 'g1': float(g1),
                   'err': float(a) - float(c) * float(g0)})
    return ev


def draw_field(ax, cfg, side):
    ax.add_patch(Rectangle((0, 0), side, side, fill=False, lw=1.5, color='k'))
    for tid, t in cfg['landmarks']['tags'].items():
        ax.plot(t['x'], t['y'], 's', color='orange', ms=5, zorder=5)
        nx, ny = {'+x': (1, 0), '-x': (-1, 0), '+y': (0, 1), '-y': (0, -1)}[t['facing']]
        ax.annotate(str(tid), (t['x'], t['y']), xytext=(t['x'] - 0.12 * nx, t['y'] - 0.12 * ny),
                    ha='center', va='center', fontsize=7)
    ax.set_aspect('equal')
    ax.set_xlim(-0.2, side + 0.2)
    ax.set_ylim(-0.2, side + 0.2)


def fig_visibility(cfg, numbers):
    model = VisibilityModel(cfg)
    side = cfg['field']['side_m']
    xs = np.round(np.arange(0, side + 1e-9, 0.02), 4)
    counts = count_maps(model, xs, xs, [0, 180])
    both = np.minimum(counts[0], counts[1])
    c = cfg['coverage']
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={'width_ratios': [1, 1.15]})
    ax = axes[0]
    cmap = plt.get_cmap('viridis', int(both.max()) + 1)
    im = ax.imshow(both, origin='lower', extent=(-0.01, side + 0.01, -0.01, side + 0.01), cmap=cmap,
                   vmin=-0.5, vmax=both.max() + 0.5)
    draw_field(ax, cfg, side)
    a, s = c['inset_row_ends_m'], c['inset_sides_m']
    ax.add_patch(Rectangle((a, s), side - 2 * a, side - 2 * s, fill=False, ls='--', lw=1.3, color='red'))
    ax.set_title('(a) min. usable tags at headings 0/180 deg\n(red: chosen virtual boundary)')
    fig.colorbar(im, ax=ax, shrink=0.8, ticks=range(int(both.max()) + 1))
    summ = json.loads((HERE / 'output' / 'visibility' / 'summary.json').read_text())
    tr = summ['rows']['x']['row_end_tradeoff']
    ax = axes[1]
    ins = [r['inset_row_ends_m'] for r in tr]
    ax.plot(ins, [100 * r['max_blind_m'] for r in tr], 'r-o', ms=2.5, label='longest blind drive at a row end')
    ax.axvline(a, color='gray', ls=':', lw=1)
    ax.set_xlabel('virtual-boundary inset at the row ends (m)')
    ax.set_ylabel('blind distance (cm)', color='r')
    ax2 = ax.twinx()
    ax2.plot(ins, [r['center_region_pct_of_field'] for r in tr], 'b-s', ms=2.5)
    ax2.set_ylabel('robot-center region (% of field)', color='b')
    ax.set_title('(b) row-end trade-off (chosen 0.30 m)')
    fig.tight_layout()
    fig.savefig(OUT / 'visibility.png', dpi=200)
    plt.close(fig)
    blind = [r for r in tr if abs(r['inset_row_ends_m'] - 0.303) < 0.011]
    numbers['visibility'] = {'k1_row_end_inset_m': summ['rows']['x']['k1']['inset_row_ends_m'],
                             'blind_at_chosen_m': blind[0]['max_blind_m'] if blind else None}


def fig_run(cfg, name, numbers):
    rows, rcfg, summ, obs = load_run(name)
    side = cfg['field']['side_m']
    plan = plan_coverage(rcfg['config'])
    legs = legs_of(rcfg['waypoints'])
    est = np.array([[float(r['x_m']), float(r['y_m']), math.radians(float(r['yaw_deg']))] for r in rows])
    grid = CoverageGrid(side, 0.01)
    grid.add_path(est, cfg['robot']['length_m'], cfg['coverage']['swath_m'])
    ct = crosstrack(rows, legs)
    t = np.array([float(r['t_s']) for r in rows]) - float(rows[0]['t_s'])
    std = np.array([max(float(r['std_x_m']), float(r['std_y_m'])) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={'width_ratios': [1, 1.25]})
    ax = axes[0]
    ax.imshow(np.where(grid.covered, 1.0, np.nan), origin='lower', extent=(0, side, 0, side),
              cmap='Blues', vmin=0, vmax=2, alpha=0.55)
    draw_field(ax, cfg, side)
    g = plan.guaranteed_rect
    ax.add_patch(Rectangle((g[0], g[2]), g[1] - g[0], g[3] - g[2], fill=False, color='tab:green', lw=1.2))
    r_ = plan.region
    ax.add_patch(Rectangle((r_[0], r_[2]), r_[1] - r_[0], r_[3] - r_[2], fill=False, ls='--',
                           color='tab:orange', lw=1.1))
    ax.plot(est[:, 0], est[:, 1], 'k-', lw=0.45)
    ax.plot(*est[0, :2], 'go', ms=4)
    ax.set_title(f'(a) {name}: estimated path and swept area\n'
                 f'guaranteed area {100 * grid.fraction(plan.guaranteed_rect):.1f}%, '
                 f'field {100 * grid.fraction():.1f}%')
    ax = axes[1]
    ax.plot(ct[:, 0], 100 * ct[:, 1], '.', ms=1.2, color='tab:blue', label='|cross-track| on rows (estimate)')
    ax.plot(t, 100 * std, '-', lw=0.6, color='tab:red', label='position 1-sigma (EKF)')
    ax.axhline(100 * cfg['coverage']['lateral_error_m'], color='k', ls=':', lw=0.8, label='e assumed (4.4 cm)')
    ax.set_xlabel('time (s)')
    ax.set_ylabel('cm')
    ax.set_ylim(0, 8)
    ax.legend(loc='upper right', markerscale=4)
    ax.set_title('(b) tracking error and localization uncertainty')
    fig.tight_layout()
    fig.savefig(OUT / f'{name}.png', dpi=200)
    plt.close(fig)
    ages = np.array([float(o['image_age_s']) for o in obs])
    status = {}
    for o in obs:
        status[o['status']] = status.get(o['status'], 0) + 1
    numbers[name] = {
        'finished': summ['finished'], 'legs': f"{summ['legs_done']}/{summ['legs_total']}",
        'run_time_s': round(t[-1], 1), 'relocalize': summ['relocalize_events'],
        'boundary': summ['boundary_events'], 'ekf_updates': summ['ekf_updates'],
        'ekf_rejected': summ['ekf_rejected'],
        'coverage_guaranteed_pct': round(100 * grid.fraction(plan.guaranteed_rect), 2),
        'coverage_region_pct': round(100 * grid.fraction(plan.region), 2),
        'coverage_field_pct': round(100 * grid.fraction(), 2),
        'crosstrack_cm': {k: round(100 * float(f(ct[:, 1])), 1) for k, f in
                          (('mean', np.mean), ('p95', lambda x: np.percentile(x, 95)),
                           ('p99', lambda x: np.percentile(x, 99)), ('max', np.max))},
        'pos_std_cm_median': round(100 * float(np.median(std)), 1),
        'image_age_s': {'median': round(float(np.median(ages)), 2),
                        'p95': round(float(np.percentile(ages, 95)), 2)},
        'detections': status,
        'skipped_legs': sum(e[1] == 'skip_leg' for e in summ['events']),
    }
    return gain_events(summ)


def fig_spin(ev1, ev2, numbers):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={'width_ratios': [1.4, 1]})
    ax = axes[0]
    for ev, name, ls in ((ev1, 'full_run1', '--'), (ev2, 'full_run2', '-')):
        for d, col in (('CCW', 'tab:blue'), ('CW', 'tab:red')):
            e = [x for x in ev if x['dir'] == d]
            ax.plot([x['t'] for x in e], [x['g1'] for x in e], ls, color=col, lw=1, label=f'{d}, {name}')
    ax.axhline(1.0, color='gray', lw=0.6, ls=':')
    ax.set_xlabel('time in run (s)')
    ax.set_ylabel('learned spin gain (actual / commanded)')
    ax.legend(ncol=2)
    ax.set_title('(a) self-calibrated spin gain')
    ax = axes[1]
    errs = {d: [x['err'] for x in ev1 + ev2 if x['dir'] == d] for d in ('CCW', 'CW')}
    ax.hist([errs['CCW'], errs['CW']], bins=np.arange(-12, 13, 2), label=['CCW', 'CW'],
            color=['tab:blue', 'tab:red'])
    ax.set_xlabel('turn-step error after calibration (deg)')
    ax.set_ylabel('count')
    ax.legend()
    ax.set_title('(b) remaining error per 35 deg step')
    fig.tight_layout()
    fig.savefig(OUT / 'spin_gain.png', dpi=200)
    plt.close(fig)
    numbers['spin'] = {d: {'n': len(v), 'mean_deg': round(float(np.mean(v)), 1), 'std_deg': round(float(np.std(v)), 1)}
                       for d, v in errs.items()}
    numbers['spin']['run2_final_gain'] = {d: [x['g1'] for x in ev2 if x['dir'] == d][-1] for d in ('CCW', 'CW')}
    numbers['spin']['run2_first_gain'] = {d: [x['g0'] for x in ev2 if x['dir'] == d][0] for d in ('CCW', 'CW')}


def visibility_check(cfg, name, numbers):
    """Tags predicted usable from the logged estimate vs tags actually used (stationary frames excluded? no: all)."""
    rows, rcfg, summ, obs = load_run(name)
    model = VisibilityModel(cfg)
    ids = list(model.ids)
    ts = np.array([float(r['t_s']) for r in rows])
    pose = np.array([[float(r['x_m']), float(r['y_m']), math.radians(float(r['yaw_deg']))] for r in rows])
    still = np.array([r['cmd'] in ('stop',) for r in rows])
    seen = {}
    for o in obs:
        if o['status'] in ('updated', 'rejected', 'ignored'):
            k = int(round(float(o['t_s']) * 10))
            seen.setdefault(k, set()).add(int(o['tag_id']))
    tp = fn = fp = 0
    for k in range(len(rows)):
        if not still[k]:
            continue
        key = int(round(ts[k] * 10))
        s = seen.get(key, set()) | seen.get(key - 1, set()) | seen.get(key + 1, set())
        if not s:
            continue
        o = model.observe(pose[k:k + 1, 0], pose[k:k + 1, 1], pose[k:k + 1, 2])
        pred = {ids[j] for j in range(len(ids)) if o['visible'][0, j]}
        tp += len(pred & s)
        fn += len(s - pred)
        fp += len(pred - s)
    numbers['visibility_check_' + name] = {'stationary_samples_tp_fn_fp': [tp, fn, fp],
                                           'precision': round(tp / max(tp + fp, 1), 3),
                                           'recall': round(tp / max(tp + fn, 1), 3)}


def monte_carlo(cfg, n, numbers):
    plan = plan_coverage(cfg)
    out = {}
    for name, g in (('model_rover', (1.0, 1.0)), ('field_rover_1.6_1.17', (1.6, 1.17))):
        c = copy.deepcopy(cfg)
        c['simulation']['spin_gain_ccw'], c['simulation']['spin_gain_cw'] = g
        res = []
        for seed in range(n):
            ctl, rows, contacts, _ = simulate(c, seed, plan)
            s, _ = summarize(c, ctl, rows, contacts, plan, seed)
            res.append(s)
        agg = lambda k, f: round(float(f([r[k] for r in res])), 3)
        out[name] = {'runs': n, 'done': sum(r['finished'] == 'done' for r in res),
                     'time_s_mean': agg('time_s', np.mean), 'time_s_max': agg('time_s', np.max),
                     'guaranteed_pct_min': agg('coverage_guaranteed_rect_pct', np.min),
                     'field_pct_mean': agg('coverage_field_pct', np.mean),
                     'true_crosstrack_p99_cm_mean': round(100 * agg('p99_row_crosstrack_m', np.mean), 1),
                     'true_crosstrack_max_cm': round(100 * agg('max_row_crosstrack_m', np.max), 1),
                     'est_error_max_cm': round(100 * agg('max_estimate_error_m', np.max), 1),
                     'relocalize_mean': agg('relocalize_events', np.mean),
                     'runs_with_wall_contact': sum(r['wall_contact_ticks'] > 0 for r in res)}
        print(name, out[name], flush=True)
    numbers['monte_carlo'] = out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mc', type=int, default=20, help='Monte Carlo runs per setting (0 = skip)')
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    numbers_path = OUT.parent / 'numbers.json'
    numbers = json.loads(numbers_path.read_text()) if numbers_path.exists() else {}
    plan = plan_coverage(cfg)
    numbers['plan'] = {'n_rows': plan.n_rows, 'spacing_cm': round(100 * plan.spacing_m, 2),
                       'max_spacing_cm': round(100 * plan.max_spacing_m, 2),
                       'path_m': plan.path_length_m, 'turns': plan.n_turns,
                       'region': plan.region, 'guaranteed_rect': plan.guaranteed_rect,
                       'guaranteed_m2': plan.guaranteed_area_m2,
                       'guaranteed_pct': round(100 * plan.guaranteed_area_m2 / plan.field_area_m2, 1),
                       'worst_case_check': verify_guarantee(cfg, plan)}
    sens = []
    for e in (0.02, 0.03, 0.044, 0.05, 0.06):
        c = copy.deepcopy(cfg)
        c['coverage']['lateral_error_m'] = e
        pl = plan_coverage(c)
        sens.append({'e_cm': 100 * e, 'spacing_cm': round(100 * pl.spacing_m, 1), 'rows': pl.n_rows,
                     'path_m': pl.path_length_m, 'guaranteed_pct': round(100 * pl.guaranteed_area_m2 / pl.field_area_m2, 1)})
    numbers['sensitivity'] = sens
    w, L = cfg['coverage']['swath_m'], plan.path_length_m
    A = plan.guaranteed_area_m2
    numbers['random_bounce_expected_pct'] = round(100 * (1 - math.exp(-w * L / A)), 1)
    fig_visibility(cfg, numbers)
    ev1 = fig_run(cfg, 'full_run1', numbers)
    ev2 = fig_run(cfg, 'full_run2', numbers)
    fig_spin(ev1, ev2, numbers)
    visibility_check(cfg, 'full_run2', numbers)
    if args.mc:
        monte_carlo(cfg, args.mc, numbers)
    numbers_path.write_text(json.dumps(numbers, indent=2))
    print(json.dumps({k: v for k, v in numbers.items() if k != 'monte_carlo'}, indent=1))


if __name__ == '__main__':
    main()
