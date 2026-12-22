"""creep_back v0022: a body that sticks out of the route lane at an angle backs into the lane and straightens."""
import math

import pytest

from relay.paths import ARTIFACTS
from relay.library import Ego, Limits, Scene, load_library, straight_lane
from relay.library.execute import unroll

LIB = ARTIFACTS / "runs" / "standoff" / "library"
pytestmark = pytest.mark.skipif(not (LIB / "v0022").exists(), reason="v0022 not present")
W = 3.0


def _scene(heading_deg, x=-1.0):
    world = Scene(ego=Ego(0.0, Limits()), route_lane=straight_lane(0.0, W),
                  left=straight_lane(-W, W, flow="opposing"), objects=())
    return world.reframe(x, 0.0, math.radians(heading_deg), speed_mps=0.0)


def _run(version, heading_deg, x=-1.0):
    lib = load_library(LIB / version)
    p = unroll(lib["creep_back"], _scene(heading_deg, x), {"speed_mps": 1.2, "distance_m": 2.4},
               ranges=dict(lib.range_of("creep_back")))
    return p


def test_skewed_out_backs_into_lane():
    old, new = _run("v0021", -20.0), _run("v0022", -20.0)
    assert old.path()[0] == "back" and new.path()[0] == "back_to_lane"
    assert abs(math.degrees(old.samples[-1].heading)) < 1.0      # samples are ego-frame: straight keeps 0
    assert math.degrees(new.samples[-1].heading) > 10.0           # turned back toward the lane heading (+20)
    assert new.ok


def test_straight_in_lane_unchanged():
    p = _run("v0022", 0.0, x=0.0)
    assert p.path()[0] == "back"
