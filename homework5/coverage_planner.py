#!/usr/bin/env python3
"""HW5 step 3: boustrophedon (lawnmower) coverage plan and its guarantee.

Region: the robot reference point stays inside the virtual boundary from
config.yaml (visibility.py analysis). Rows are parallel to `row_direction`,
driven alternately in both directions, joined at the row ends by
turn 90 deg -> drive one row spacing -> turn 90 deg.

Coverage guarantee (deterministic, under bounded tracking error):
  Let w = swath (cleaned width), L = robot length, e = max lateral deviation of
  the robot from a planned row, e_end = max along-row error at a row end.
  Row k sweeps the band [v_k - w/2, v_k + w/2] shifted by at most e, so it
  surely cleans [v_k - (w/2 - e), v_k + (w/2 - e)]. Neighbouring rows leave no
  gap iff  d <= w - 2e.  Then the rectangle
      u in [u0 - L/2 + e_end, u1 + L/2 - e_end]
      v in [v0 - w/2 + e,     v1 + w/2 - e]
  is cleaned completely, in a bounded time (path length / speed + turns).
  The check below sweeps the worst-case shifted rows over a grid to confirm it.

Runs without ROS:  python3 homework5/coverage_planner.py
"""
import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from coverage import CoverageGrid
from visibility import load_config

HERE = Path(__file__).resolve().parent


@dataclass
class CoveragePlan:
    region: tuple            # (x0, x1, y0, y1) robot reference point limits
    row_direction: str
    n_rows: int
    spacing_m: float
    max_spacing_m: float     # w - 2e
    waypoints: list = field(default_factory=list)  # dicts x, y, yaw, kind, row
    path_length_m: float = 0.0
    n_turns: int = 0
    est_time_s: float = 0.0
    guaranteed_rect: tuple = ()
    guaranteed_area_m2: float = 0.0
    field_area_m2: float = 0.0
    guarantee_holds: bool = True


class Frame:
    """(u along rows, v across rows) <-> (x, y) for the configured row direction."""

    def __init__(self, row_direction):
        self.along_x = row_direction == 'x'

    def xy(self, u, v):
        return (u, v) if self.along_x else (v, u)

    def heading(self, du, dv):
        return math.atan2(dv, du) if self.along_x else math.atan2(du, dv)

    def rect(self, u0, u1, v0, v1):
        return (u0, u1, v0, v1) if self.along_x else (v0, v1, u0, u1)


def region_bounds(cfg):
    side = cfg['field']['side_m']
    c = cfg['coverage']
    a, s = c['inset_row_ends_m'], c['inset_sides_m']
    return (a, side - a, s, side - s)          # (u0, u1, v0, v1)


def plan_coverage(cfg):
    c, ex = cfg['coverage'], cfg['execution']
    side = cfg['field']['side_m']
    w, e, e_end = c['swath_m'], c['lateral_error_m'], c['end_error_m']
    length = cfg['robot']['length_m']
    fr = Frame(c['row_direction'])
    u0, u1, v0, v1 = region_bounds(cfg)

    d_max = w - 2 * e
    if d_max <= 0:
        raise ValueError(f'lateral error {e} m >= swath/2: no spacing can guarantee coverage')
    width = v1 - v0
    n_rows = int(math.ceil(width / d_max - 1e-9)) + 1
    d = width / (n_rows - 1)

    lo_u, lo_v = (s == 'low' for s in c.get('start_corner', ['low', 'low']))
    us = (u0, u1) if lo_u else (u1, u0)
    vs = [v0 + k * d for k in range(n_rows)]
    if not lo_v:
        vs = vs[::-1]

    wps, length_m, turns = [], 0.0, 0
    for k, v in enumerate(vs):
        a, b = us if k % 2 == 0 else us[::-1]
        yaw = fr.heading(b - a, 0.0)
        wps.append(dict(zip(('x', 'y'), fr.xy(a, v)), yaw=yaw, kind='row_start', row=k))
        wps.append(dict(zip(('x', 'y'), fr.xy(b, v)), yaw=yaw, kind='row_end', row=k))
        length_m += abs(b - a)
        if k + 1 < n_rows:
            length_m += abs(vs[k + 1] - v)
            turns += 2
    speed = ex['speed_m_s']
    turn_t = math.pi / 2 / math.radians(ex['turn_rate_deg_s']) + ex['per_turn_overhead_s']

    g = (u0 - length / 2 + e_end, u1 + length / 2 - e_end,
         v0 - w / 2 + e, v1 + w / 2 - e)
    garea = (g[1] - g[0]) * (g[3] - g[2])
    return CoveragePlan(
        region=fr.rect(u0, u1, v0, v1), row_direction=c['row_direction'], n_rows=n_rows,
        spacing_m=round(d, 4), max_spacing_m=round(d_max, 4), waypoints=wps,
        path_length_m=round(length_m, 3), n_turns=turns,
        est_time_s=round(length_m / speed + turns * turn_t, 1),
        guaranteed_rect=tuple(round(x, 4) for x in fr.rect(*g)),
        guaranteed_area_m2=round(garea, 3), field_area_m2=round(side * side, 3),
        guarantee_holds=d <= d_max + 1e-12)


def plan_poses(plan, lateral_offsets=None, end_shrink=0.0):
    """Pose sequence (x, y, yaw) that follows the plan, including the in-place
    turns. Optional per-row lateral offsets and row-end shortening model the
    tracking errors used in the guarantee."""
    fr = Frame(plan.row_direction)
    poses = []
    rows = [plan.waypoints[i:i + 2] for i in range(0, len(plan.waypoints), 2)]
    for k, (s, t) in enumerate(rows):
        (us, vs), (ut, _) = [fr.xy(p['x'], p['y']) if fr.along_x else (p['y'], p['x'])
                             for p in (s, t)]
        off = 0.0 if lateral_offsets is None else lateral_offsets[k]
        sign = 1.0 if ut > us else -1.0
        a, b = us + sign * end_shrink, ut - sign * end_shrink
        yaw = s['yaw']
        if poses:                                   # turn to the row heading in place
            poses.append((*fr.xy(a, vs + off), yaw))
        poses.append((*fr.xy(a, vs + off), yaw))
        poses.append((*fr.xy(b, vs + off), yaw))
        if k + 1 < len(rows):                       # turn toward the next row, shift
            nv = rows[k + 1][0]
            _, nvv = fr.xy(nv['x'], nv['y']) if fr.along_x else (nv['y'], nv['x'])
            shift_yaw = fr.heading(0.0, nvv - vs)
            poses.append((*fr.xy(b, vs + off), shift_yaw))
            noff = 0.0 if lateral_offsets is None else lateral_offsets[k + 1]
            poses.append((*fr.xy(b, nvv + noff), shift_yaw))
    return poses


def verify_guarantee(cfg, plan, res=0.01):
    """Sweep worst-case shifted rows; the guaranteed rectangle must be covered.

    Worst case for the strip between rows s and s+1: every row up to s is
    shifted by e away from it (toward lower v) and every later row by e the
    other way, so no other row can fill the gap either. s = -1 / n-1 (all rows
    shifted inward) test the two outer edges. Rows are also shortened by
    e_end at both ends. Returns the smallest covered fraction of the
    guaranteed rectangle over all patterns and the pattern that gave it."""
    c, side = cfg['coverage'], cfg['field']['side_m']
    w, e, L = c['swath_m'], c['lateral_error_m'], cfg['robot']['length_m']
    fr = Frame(plan.row_direction)
    v_rows = [fr.xy(p['x'], p['y'])[1] if fr.along_x else p['x']
              for p in plan.waypoints if p['kind'] == 'row_start']
    ascending = v_rows[-1] > v_rows[0]
    x0, x1, y0, y1 = plan.guaranteed_rect
    inner = (x0 + res, x1 - res, y0 + res, y1 - res)       # ignore boundary cells
    worst = (2.0, None)
    for s in range(-1, plan.n_rows):
        # rank of each row along +v; rows at or below the split move to -v
        order = sorted(range(plan.n_rows), key=lambda k: v_rows[k] if ascending else -v_rows[k])
        rank = {k: i for i, k in enumerate(order)}
        offs = [-e if rank[k] <= s else e for k in range(plan.n_rows)]
        grid = CoverageGrid(side, res)
        grid.add_path(plan_poses(plan, offs, c['end_error_m']), L, w)
        f = grid.fraction(inner)
        if f < worst[0]:
            worst = (f, s)
    return {'min_fraction': round(worst[0], 5), 'worst_split_after_row': worst[1],
            'patterns_checked': plan.n_rows + 1}


def draw(cfg, plan, out_png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    side = cfg['field']['side_m']
    grid = CoverageGrid(side, 0.01)
    grid.add_path(plan_poses(plan), cfg['robot']['length_m'], cfg['coverage']['swath_m'])
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.imshow(np.where(grid.covered, 1.0, np.nan), origin='lower', extent=(0, side, 0, side),
              cmap='Blues', vmin=0, vmax=2, alpha=0.6)
    ax.add_patch(Rectangle((0, 0), side, side, fill=False, lw=2, color='k'))
    for tid, t in cfg['landmarks']['tags'].items():
        ax.plot(t['x'], t['y'], 's', color='orange', ms=7)
        ax.annotate(str(tid), (t['x'], t['y']), textcoords='offset points', xytext=(6, 6), fontsize=7)
    x0, x1, y0, y1 = plan.region
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls='--', lw=1.5,
                           color='tab:orange', label='virtual boundary (robot center)'))
    gx0, gx1, gy0, gy1 = plan.guaranteed_rect
    ax.add_patch(Rectangle((gx0, gy0), gx1 - gx0, gy1 - gy0, fill=False, lw=1.5,
                           color='tab:green', label='guaranteed cleaned area'))
    P = np.array([(p['x'], p['y']) for p in plan.waypoints])
    ax.plot(P[:, 0], P[:, 1], '-', color='tab:red', lw=0.6, label='planned path')
    ax.plot(*P[0], 'go', ms=8, label='start')
    ax.set_xlim(-0.1, side + 0.1)
    ax.set_ylim(-0.1, side + 0.1)
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title(f'{plan.n_rows} rows, spacing {100 * plan.spacing_m:.1f} cm, path '
                 f'{plan.path_length_m:.1f} m, ~{plan.est_time_s / 60:.1f} min', fontsize=10)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=8)
    fig.savefig(out_png, dpi=130, bbox_inches='tight')
    plt.close(fig)
    return grid


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=str(HERE / 'config.yaml'))
    p.add_argument('--out', default=str(HERE / 'output' / 'plan'))
    args = p.parse_args()
    cfg = load_config(args.config)
    plan = plan_coverage(cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    grid = draw(cfg, plan, out / 'plan.png')
    check = verify_guarantee(cfg, plan)
    summary = {k: v for k, v in asdict(plan).items() if k != 'waypoints'}
    summary.update({
        'guaranteed_pct_of_field': round(100 * plan.guaranteed_area_m2 / plan.field_area_m2, 1),
        'nominal_swept_pct_of_field': round(100 * grid.fraction(), 1),
        'worst_case_coverage_of_guaranteed_rect': check,
    })
    (out / 'plan.json').write_text(json.dumps({**summary, 'waypoints': plan.waypoints}, indent=2))
    print(json.dumps(summary, indent=2))
    print(f'wrote {out / "plan.png"} and {out / "plan.json"}')


if __name__ == '__main__':
    main()
