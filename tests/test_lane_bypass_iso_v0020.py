"""lane_bypass iso v0020: an empty oncoming lane is clear only as far as perception reaches; a phantom car at
phantom_range_m closes gaps that need longer than it takes to arrive."""
import importlib.util
import math
from types import SimpleNamespace

import pytest

from relay.paths import ARTIFACTS
from relay.library import Ego, Limits, Obj, Scene, straight_lane, load_library
from relay.library.rollout import Rollout

ISO = ARTIFACTS / "runs" / "iso" / "library" / "v0020"
pytestmark = pytest.mark.skipif(not ISO.exists(), reason="iso v0020 not present")


def _gap(works_len, objs=(), **over):
    spec = importlib.util.spec_from_file_location("lane_bypass_iso_v0020", ISO / "lane_bypass.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    lib = load_library(ISO)
    a = lib["lane_bypass"].bind({"side": "left"}, lib.range_of("lane_bypass"))
    sc = Scene(ego=Ego(0.0, Limits()), route_lane=straight_lane(0.0, 3.0),
               left=straight_lane(-3.0, 3.0, flow="opposing"),
               objects=(Obj("works", "static", 0.0, 12.0 + 0.5 * works_len, length_m=works_len, width_m=2.0),) + tuple(objs))
    return m.gap_open(Rollout(Limits()), sc, a, SimpleNamespace(**{**m.PARAMS, **over}))


def test_empty_lane_open_only_if_a_car_beyond_sight_could_not_arrive():
    assert _gap(4.0, phantom_range_m=300.0)
    assert not _gap(4.0)              # 35 m stretch, 6.4 s from standstill; a car 80 m out at 25 m/s arrives in 1.8 s


def test_long_obstruction_with_fast_traffic_seen_is_closed():
    gone = Obj("car", "vehicle", -3.0, -20.0, heading=math.pi, length_m=4.7, width_m=2.0, vy=-14.0)
    assert not _gap(25.0, [gone])


def test_gap_lost_ignores_the_phantom():
    spec = importlib.util.spec_from_file_location("lane_bypass_iso_v0020b", ISO / "lane_bypass.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    lib = load_library(ISO)
    a = lib["lane_bypass"].bind({"side": "left"}, lib.range_of("lane_bypass"))
    sc = Scene(ego=Ego(0.0, Limits()), route_lane=straight_lane(0.0, 3.0),
               left=straight_lane(-3.0, 3.0, flow="opposing"),
               objects=(Obj("works", "static", 0.0, 14.0, length_m=4.0, width_m=2.0),))
    p = SimpleNamespace(**m.PARAMS)
    assert not m.gap_open(Rollout(Limits()), sc, a, p)
    assert not m.gap_lost(Rollout(Limits()), sc, a, p)
