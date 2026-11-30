"""Swept-area coverage on a grid.

The robot body (length x swath, centered on the robot reference point, which
sits ~ at the body center) is swept along a sequence of poses; every grid cell
whose center falls inside the footprint at some pose counts as covered, so
overlaps are counted once. Shared by the planner's guarantee check, the
simulator and the evaluation of real runs.
"""
import math

import numpy as np


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class CoverageGrid:
    def __init__(self, side, res=0.01):
        self.side = side
        self.res = res
        self.n = int(round(side / res))
        self.centers = (np.arange(self.n) + 0.5) * res
        self.covered = np.zeros((self.n, self.n), dtype=bool)   # [iy, ix]

    def add_footprint(self, x, y, yaw, length, width):
        r = 0.5 * math.hypot(length, width)
        i0 = max(0, int((x - r) / self.res))
        i1 = min(self.n, int((x + r) / self.res) + 2)
        j0 = max(0, int((y - r) / self.res))
        j1 = min(self.n, int((y + r) / self.res) + 2)
        if i0 >= i1 or j0 >= j1:
            return
        dx = self.centers[i0:i1][None, :] - x
        dy = self.centers[j0:j1][:, None] - y
        c, s = math.cos(yaw), math.sin(yaw)
        u = c * dx + s * dy
        v = -s * dx + c * dy
        self.covered[j0:j1, i0:i1] |= (np.abs(u) <= length / 2) & (np.abs(v) <= width / 2)

    def add_path(self, poses, length, width, step=None, ang_step=math.radians(3)):
        """Sweep the footprint along poses (x, y, yaw), interpolating so that
        consecutive footprints are at most `step` m / `ang_step` rad apart."""
        step = step or self.res
        poses = np.asarray(poses, dtype=float)
        if len(poses) == 0:
            return
        self.add_footprint(*poses[0], length, width)
        for p, q in zip(poses[:-1], poses[1:]):
            dyaw = wrap(q[2] - p[2])
            n = max(1, int(math.ceil(max(math.hypot(q[0] - p[0], q[1] - p[1]) / step,
                                         abs(dyaw) / ang_step))))
            for k in range(1, n + 1):
                t = k / n
                self.add_footprint(p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]),
                                   p[2] + t * dyaw, length, width)

    def mask(self, rect):
        """Cells whose centers lie inside rect = (x0, x1, y0, y1)."""
        x0, x1, y0, y1 = rect
        mx = (self.centers >= x0) & (self.centers <= x1)
        my = (self.centers >= y0) & (self.centers <= y1)
        return my[:, None] & mx[None, :]

    def fraction(self, rect=None):
        m = np.ones_like(self.covered) if rect is None else self.mask(rect)
        return float(self.covered[m].mean()) if m.any() else float('nan')

    def area(self):
        return float(self.covered.sum()) * self.res ** 2
