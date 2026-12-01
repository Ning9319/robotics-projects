#!/usr/bin/env python3
"""Which tags can the camera see from each pose, and where must the robot stay?

Camera model: pinhole with the HW2 calibration. A tag is usable when its four
corners are inside the image, it faces the camera, and it is within the range
and viewing-angle limits (checked against HW3 and HW5 detections). From the
visibility maps this script derives the virtual boundary for the lawnmower rows.

    python3 homework5/visibility.py                    # maps + boundary summary
    python3 homework5/visibility.py --pose 0.5 1.2 0   # tags visible from one pose
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
FACING = {'+x': (1.0, 0.0), '-x': (-1.0, 0.0), '+y': (0.0, 1.0), '-y': (0.0, -1.0)}


def load_config(path=HERE / 'config.yaml'):
    return yaml.safe_load(Path(path).read_text())


class VisibilityModel:
    def __init__(self, cfg):
        lm = cfg['landmarks']
        self.side = cfg['field']['side_m']
        self.ids = np.array(list(lm['tags'].keys()))
        self.centers = np.array([[t['x'], t['y']] for t in lm['tags'].values()], float)
        self.normals = np.array([FACING[t['facing']] for t in lm['tags'].values()], float)
        half, h = lm['tag_size_m'] / 2, lm['center_height_m']
        tangent = np.column_stack((-self.normals[:, 1], self.normals[:, 0]))
        corners = []
        for s, dz in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            xy = self.centers + s * half * tangent
            corners.append(np.column_stack((xy, np.full(len(xy), h + dz * half))))
        self.corners = np.stack(corners, axis=1)              # (N, 4, 3) world
        self.tag_h = h

        cam = cfg['camera']
        self.cam_fwd, self.cam_left, self.cam_h = cam['position_m']
        self.fx, self.fy, self.cx, self.cy = cam['fx'], cam['fy'], cam['cx'], cam['cy']
        self.w, self.h = cam['width_px'], cam['height_px']
        det = cfg['detection']
        self.margin = det['image_margin_px']
        self.max_range = det['max_range_m']
        self.max_view = math.radians(det['max_view_deg'])

    def observe(self, x, y, yaw):
        """Poses (arrays of equal shape S) -> dict of (S, N) arrays.

        'visible' is the detection mask; 'range'/'bearing' are horizontal, from
        the robot reference point, like homework3/tag_measurement.measure().
        """
        x, y, yaw = (np.asarray(v, float)[..., None] for v in (x, y, yaw))
        c, s = np.cos(yaw), np.sin(yaw)
        # Tag corners in the robot frame (+x forward, +y left, z up).
        dx = self.corners[..., 0] - x[..., None]               # (S, N, 4)
        dy = self.corners[..., 1] - y[..., None]
        xr = c[..., None] * dx + s[..., None] * dy
        yr = -s[..., None] * dx + c[..., None] * dy
        # Robot -> camera optical frame (z forward, x right, y down).
        zc = xr - self.cam_fwd
        xc = -(yr - self.cam_left)
        yc = -(self.corners[..., 2] - self.cam_h)
        with np.errstate(divide='ignore', invalid='ignore'):
            u = self.fx * xc / zc + self.cx
            v = self.fy * yc / zc + self.cy
        m = self.margin
        in_image = ((zc > 0.05) & (u >= m) & (u <= self.w - 1 - m)
                    & (v >= m) & (v <= self.h - 1 - m)).all(axis=-1)

        # Tag center: range/bearing from the robot reference, view angle from the camera.
        dxc, dyc = self.centers[:, 0] - x, self.centers[:, 1] - y
        rng = np.hypot(dxc, dyc)
        bearing = np.arctan2(-s * dxc + c * dyc, c * dxc + s * dyc)
        camx = x + c * self.cam_fwd - s * self.cam_left
        camy = y + s * self.cam_fwd + c * self.cam_left
        los = np.stack((self.centers[:, 0] - camx, self.centers[:, 1] - camy,
                        np.broadcast_to(self.tag_h - self.cam_h, rng.shape)), axis=-1)
        n3 = np.concatenate((self.normals, np.zeros((len(self.normals), 1))), axis=1)
        facing = (los * n3).sum(-1) < 0                         # tag normal points at camera
        cos_view = np.abs((los * n3).sum(-1)) / np.linalg.norm(los, axis=-1)
        view = np.arccos(np.clip(cos_view, -1, 1))
        visible = in_image & facing & (rng <= self.max_range) & (view <= self.max_view)
        return {'visible': visible, 'range': rng, 'bearing': bearing, 'view': view}


def count_maps(model, xs, ys, headings_deg):
    """(len(headings), len(ys), len(xs)) number of visible tags."""
    X, Y = np.meshgrid(xs, ys)
    out = np.empty((len(headings_deg),) + X.shape, dtype=np.int16)
    for k, hdg in enumerate(headings_deg):
        out[k] = model.observe(X, Y, np.full_like(X, math.radians(hdg)))['visible'].sum(-1)
    return out


def best_rectangle(ok, xs, ys, side, phys):
    """Largest rectangle, symmetric about the field center per axis, inside
    which every grid cell is ok. Returns (inset_x, inset_y) or None."""
    best, best_area = None, -1.0
    insets = np.round(np.arange(phys, side / 2, 0.01), 3)
    for ix in insets:
        cols = (xs >= ix - 1e-9) & (xs <= side - ix + 1e-9)
        if not cols.any():
            break
        col_ok = ok[:, cols].all(axis=1)                       # per row of y
        for iy in insets:
            rows = (ys >= iy - 1e-9) & (ys <= side - iy + 1e-9)
            if not rows.any():
                break
            area = (side - 2 * ix) * (side - 2 * iy)
            if area <= best_area:
                break                                          # larger iy only shrinks
            if col_ok[rows].all():
                best, best_area = (float(ix), float(iy)), area
                break
    return best


def blind_tail(counts_toward_wall, xs, x_end, toward_plus):
    """Longest stretch at the end of a row (driving toward a wall) with no tag."""
    seg = xs <= x_end + 1e-9 if toward_plus else xs >= x_end - 1e-9
    c = counts_toward_wall[seg] if toward_plus else counts_toward_wall[seg][::-1]
    blind = 0
    for v in c[::-1]:
        if v > 0:
            break
        blind += 1
    return blind


def row_end_tradeoff(counts, idx, name, xs, ys, side, phys, step):
    """For each row-end inset: the longest blind (dead-reckoning) stretch at a row end."""
    out = []
    for inset in np.round(np.arange(phys, 0.62, 0.02), 3):
        worst = 0.0
        for j, v in enumerate(ys):
            if not (phys <= v <= side - phys):
                continue
            if name == 'x':
                fwd, back = counts[idx[0]][j, :], counts[idx[180]][j, :]
            else:
                fwd, back = counts[idx[90]][:, j], counts[idx[270]][:, j]
            t = max(blind_tail(fwd, xs, side - inset, True), blind_tail(back, xs, inset, False))
            worst = max(worst, t * step)
        area = (side - 2 * inset) * (side - 2 * phys)
        out.append({'inset_row_ends_m': float(inset), 'max_blind_m': round(worst, 3),
                    'center_region_pct_of_field': round(100 * area / side**2, 1)})
    return out


def analyze(cfg, step, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    model = VisibilityModel(cfg)
    side = model.side
    phys = cfg['robot']['radius_m'] + cfg['robot']['wall_buffer_m']
    k_req = cfg['coverage']['min_visible_tags']
    xs = np.round(np.arange(0.0, side + 1e-9, step), 4)
    ys = xs.copy()
    headings = np.arange(0, 360, 5)
    counts = count_maps(model, xs, ys, headings)               # (H, Y, X)
    idx = {h: int(np.where(headings == h)[0][0]) for h in (0, 90, 180, 270)}
    inside = ((xs[None, :] >= phys) & (xs[None, :] <= side - phys)
              & (ys[:, None] >= phys) & (ys[:, None] <= side - phys))

    summary = {'grid_step_m': step, 'physical_inset_m': phys,
               'field_area_m2': side * side, 'rows': {}}
    # rows along x are driven at 0 and 180 deg, rows along y at 90 and 270 deg
    for name, (ha, hb) in {'x': (0, 180), 'y': (90, 270)}.items():
        both = np.minimum(counts[idx[ha]], counts[idx[hb]])
        entry = {}
        for k in sorted({1, 2, k_req}):
            rect = best_rectangle(both >= k, xs, ys, side, phys)
            if rect is None:
                entry[f'k{k}'] = None
                continue
            ix, iy = rect
            along, across = (ix, iy) if name == 'x' else (iy, ix)
            area = (side - 2 * ix) * (side - 2 * iy)
            entry[f'k{k}'] = {'inset_x_m': ix, 'inset_y_m': iy,
                              'inset_row_ends_m': along, 'inset_sides_m': across,
                              'center_region_m2': round(area, 3),
                              'center_region_pct_of_field': round(100 * area / side**2, 1)}
        entry['row_end_tradeoff'] = row_end_tradeoff(counts, idx, name, xs, ys, side, phys, step)
        summary['rows'][name] = entry

    spin_any = (counts > 0).any(axis=0)
    summary['spin_in_place_always_finds_tag'] = bool(spin_any[inside].all())
    summary['headings_without_tag_pct_max'] = round(
        float(100 * (counts == 0).mean(axis=0)[inside].max()), 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2))

    # ---- figures -------------------------------------------------------
    ext = [xs[0] - step / 2, xs[-1] + step / 2, ys[0] - step / 2, ys[-1] + step / 2]
    vmax = int(counts.max())
    cmap = plt.get_cmap('viridis', vmax + 1)

    def draw_field(ax, title):
        ax.plot([0, side, side, 0, 0], [0, 0, side, side, 0], 'k-', lw=1.5)
        ax.plot([phys, side - phys, side - phys, phys, phys],
                [phys, phys, side - phys, side - phys, phys], 'w:', lw=1)
        for tid, (cx, cy), (nx, ny) in zip(model.ids, model.centers, model.normals):
            ax.plot([cx - 0.08 * ny, cx + 0.08 * ny], [cy + 0.08 * nx, cy - 0.08 * nx],
                    color='orange', lw=4, solid_capstyle='butt')
            ax.annotate(str(tid), (cx, cy), xytext=(cx - 0.13 * nx, cy - 0.13 * ny),
                        ha='center', va='center', fontsize=8, color='black')
        ax.set_xlim(-0.2, side + 0.2)
        ax.set_ylim(-0.2, side + 0.2)
        ax.set_aspect('equal')
        ax.set_title(title, fontsize=10)

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    for ax, h in zip(axes.flat, (90, 0, 180, 270)):
        im = ax.imshow(counts[idx[h]], origin='lower', extent=ext, cmap=cmap,
                       vmin=-0.5, vmax=vmax + 0.5)
        draw_field(ax, f'heading {h} deg: number of visible tags')
        ax.annotate('', xy=(side / 2 + 0.25 * math.cos(math.radians(h)),
                            side / 2 + 0.25 * math.sin(math.radians(h))),
                    xytext=(side / 2, side / 2),
                    arrowprops=dict(arrowstyle='->', color='white', lw=2))
    fig.colorbar(im, ax=axes, shrink=0.6, label='visible tags', ticks=range(vmax + 1))
    fig.savefig(out_dir / 'visible_by_heading.png', dpi=130, bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    for ax, name, (ha, hb) in ((axes[0], 'x', (0, 180)), (axes[1], 'y', (90, 270))):
        both = np.minimum(counts[idx[ha]], counts[idx[hb]])
        im = ax.imshow(both, origin='lower', extent=ext, cmap=cmap, vmin=-0.5, vmax=vmax + 0.5)
        draw_field(ax, f'rows along {name}: min tags at headings {ha}/{hb}')
        for k, color in ((1, 'red'), (2, 'cyan')):
            r = summary['rows'][name].get(f'k{k}')
            if r:
                ix, iy = r['inset_x_m'], r['inset_y_m']
                ax.plot([ix, side - ix, side - ix, ix, ix], [iy, iy, side - iy, side - iy, iy],
                        color=color, lw=2, label=f'>= {k} tag(s): {r["center_region_pct_of_field"]}% of field')
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.06), fontsize=8)
    fig.colorbar(im, ax=axes[:2], shrink=0.8, label='visible tags', ticks=range(vmax + 1))
    pct = 100 * (counts == 0).mean(axis=0)
    im2 = axes[2].imshow(pct, origin='lower', extent=ext, cmap='magma_r', vmin=0, vmax=100)
    draw_field(axes[2], 'headings with NO visible tag (%)')
    fig.colorbar(im2, ax=axes[2], shrink=0.8, label='% of headings')
    fig.savefig(out_dir / 'boundary.png', dpi=130, bbox_inches='tight')
    plt.close(fig)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=str(HERE / 'config.yaml'))
    p.add_argument('--grid', type=float, default=0.02, help='grid step (m)')
    p.add_argument('--out', default=str(HERE / 'output' / 'visibility'))
    p.add_argument('--pose', type=float, nargs=3, metavar=('X', 'Y', 'YAW_DEG'),
                   help='only list the tags visible from this pose')
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.pose:
        model = VisibilityModel(cfg)
        x, y, yaw = args.pose
        o = model.observe(np.array([x]), np.array([y]), np.array([math.radians(yaw)]))
        for j, tid in enumerate(model.ids):
            if o['visible'][0, j]:
                print(f'tag {tid:2d}: range {o["range"][0, j]:.2f} m, bearing '
                      f'{math.degrees(o["bearing"][0, j]):6.1f} deg, view {math.degrees(o["view"][0, j]):4.1f} deg')
        if not o['visible'][0].any():
            print('no tag visible')
        return
    summary = analyze(cfg, args.grid, Path(args.out))
    print(json.dumps(summary, indent=2))
    print(f'figures in {args.out}')


if __name__ == '__main__':
    main()
