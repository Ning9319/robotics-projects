import copy
import math

import pytest

from coverage import CoverageGrid
from coverage_planner import plan_coverage, plan_poses, region_bounds, verify_guarantee
from visibility import load_config


@pytest.fixture
def cfg():
    return load_config()


def test_footprint_area():
    g = CoverageGrid(2.44, 0.005)
    g.add_footprint(1.0, 1.0, math.radians(30), 0.175, 0.17)
    assert g.area() == pytest.approx(0.175 * 0.17, rel=0.03)


def test_rows_inside_region_and_spacing(cfg):
    plan = plan_coverage(cfg)
    x0, x1, y0, y1 = plan.region
    for p in plan.waypoints:
        assert x0 - 1e-9 <= p['x'] <= x1 + 1e-9 and y0 - 1e-9 <= p['y'] <= y1 + 1e-9
    c = cfg['coverage']
    assert plan.spacing_m <= c['swath_m'] - 2 * c['lateral_error_m'] + 1e-9
    assert plan.guarantee_holds


def test_worst_case_errors_still_cover_guaranteed_rect(cfg):
    plan = plan_coverage(cfg)
    assert verify_guarantee(cfg, plan)['min_fraction'] == 1.0


def test_check_detects_gaps_when_error_exceeds_e(cfg):
    plan = plan_coverage(cfg)
    worse = copy.deepcopy(cfg)
    worse['coverage']['lateral_error_m'] *= 1.5       # robot worse than assumed
    assert verify_guarantee(worse, plan)['min_fraction'] < 1.0


def test_row_direction_y_is_symmetric(cfg):
    a = plan_coverage(cfg)
    c = copy.deepcopy(cfg)
    c['coverage']['row_direction'] = 'y'
    b = plan_coverage(c)
    assert (a.n_rows, a.spacing_m, a.path_length_m, a.guaranteed_area_m2) == \
           (b.n_rows, b.spacing_m, b.path_length_m, b.guaranteed_area_m2)
    assert verify_guarantee(c, b)['min_fraction'] == 1.0


def test_poses_alternate_direction(cfg):
    plan = plan_coverage(cfg)
    yaws = [p['yaw'] for p in plan.waypoints if p['kind'] == 'row_start']
    assert yaws[0] == pytest.approx(0.0) and abs(yaws[1]) == pytest.approx(math.pi)
    assert len(plan_poses(plan)) > 2 * plan.n_rows
