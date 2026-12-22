"""lane_bypass v0025: standing in the oncoming lane beside a work zone, nose to nose with a waiting car, the car
backs straight past the box it had passed (sideways clearance 0.3 m) and gives the lane back."""
import importlib.util
import math
from types import SimpleNamespace

import pytest

from relay.paths import ARTIFACTS
from relay.library import Ego, Limits, Obj, Scene, straight_lane
from relay.library.rollout import Rollout

LIB = ARTIFACTS / "runs" / "standoff" / "library"
pytestmark = pytest.mark.skipif(not (LIB / "v0025").exists(), reason="v0025 not present")
W = 2.75


def _module(version, name="lane_bypass"):
    spec = importlib.util.spec_from_file_location(f"{name}_{version}", LIB / version / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _scene():
    objs = [Obj(f"cone{i}", "static", W - 0.75, -1.0 + 2.0 * i, length_m=0.4, width_m=0.4) for i in range(5)]
    objs += [Obj("box", "static", W + 0.15, -6.4, heading=math.radians(-73), length_m=2.4, width_m=1.5),
             Obj("car", "vehicle", 0.3, 10.5, heading=math.pi, length_m=4.5, width_m=1.9)]
    return Scene(ego=Ego(0.0, Limits()), route_lane=straight_lane(W, W),
                 left=straight_lane(0.0, W, flow="opposing"), objects=tuple(objs))


@pytest.mark.parametrize("version,expect", [("v0024", False), ("v0025", True)])
def test_in_their_way_backs_past_the_box(version, expect):
    m = _module(version)
    p = SimpleNamespace(**m.PARAMS)
    a = SimpleNamespace(side="left", entry_s=2.0, accel_mps2=3.5, speed_mps=13.0, return_s=1.0)
    sc = _scene()
    ro = Rollout(sc.ego.limits)
    assert m._standoff(ro, sc, a, p)
    assert m.in_their_way(ro, sc, a, p) is expect
    if expect:
        probe = ro.fork()
        m.give_back(probe, sc, a, p)
        assert probe.y < -10.0 and m._sticks_out(probe, sc, a, p) <= 0.0
