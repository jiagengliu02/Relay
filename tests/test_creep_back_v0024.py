"""creep_back v0024: a car passing the nose does not cut the reverse short; the car ends inside the lane."""
import math

import numpy as np
import pytest

from relay.paths import ARTIFACTS
from relay.library import Ego, Limits, Obj, Scene, load_library, straight_lane
from relay.library.execute import unroll
from relay.library.geometry import box_corners

LIB = ARTIFACTS / "runs" / "standoff" / "library"
pytestmark = pytest.mark.skipif(not (LIB / "v0024").exists(), reason="v0024 not present")
W = 3.0


def _scene(heading_deg, x=-1.0, passing=False):
    objs = ()
    if passing:     # an oncoming car in the next lane, about to pass the ego's nose
        objs = (Obj("car", "vehicle", -W, 12.0, heading=math.pi, length_m=4.5, width_m=1.9, vy=-8.0),)
    world = Scene(ego=Ego(0.0, Limits()), route_lane=straight_lane(0.0, W),
                  left=straight_lane(-W, W, flow="opposing"), objects=objs)
    return world.reframe(x, 0.0, math.radians(heading_deg), speed_mps=0.0)


def _run(version, sc):
    lib = load_library(LIB / version)
    return unroll(lib["creep_back"], sc, {"speed_mps": 1.2, "distance_m": 2.4},
                  ranges=dict(lib.range_of("creep_back")))


def _worst_corner(sc, smp):
    lim = Limits()
    lane = sc.route_lane
    return max(abs(float(lane.center.project(c)[1]))
               for c in box_corners(smp.x, smp.y, smp.heading, lim.length_m, lim.width_m))


def _skew(sc, smp):
    lane = sc.route_lane
    t = lane.center.tangent(lane.center.project(np.array([smp.x, smp.y]))[0])
    return math.degrees(smp.heading - math.atan2(float(t[0]), float(t[1])))


def test_ends_inside_the_lane_and_straight():
    sc = _scene(-15.0)
    p = _run("v0024", sc)
    assert p.ok and p.path()[0] == "back_to_lane"
    end = p.samples[-1]
    assert _worst_corner(sc, end) <= 0.5 * W + 0.01
    assert abs(_skew(sc, end)) <= 6.0
    old = _run("v0023", sc).samples[-1]
    assert _worst_corner(sc, end) < _worst_corner(sc, old)


def test_passing_car_does_not_cut_the_reverse():
    sc = _scene(-15.0, passing=True)
    new = _run("v0024", sc)
    assert "halt" in new.path()
    assert new.segments[0].step == "back_to_lane" and new.segments[0].t1 > 2.5
    assert _worst_corner(sc, new.samples[-1]) <= 0.5 * W + 0.01
