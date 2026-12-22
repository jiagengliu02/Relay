"""back_bypass v0026: a lane of the own direction with flowing traffic and cars parked far ahead in it still
gives a pass line, and the gap is judged like lane_bypass's (followers far back, leaders moving on)."""
import importlib.util
from types import SimpleNamespace

import pytest

from relay.paths import ARTIFACTS
from relay.library import Ego, Limits, Obj, Scene, straight_lane
from relay.library.rollout import Rollout

LIB = ARTIFACTS / "runs" / "standoff" / "library"
pytestmark = pytest.mark.skipif(not (LIB / "v0026").exists(), reason="v0026 not present")
W = 3.25


def _module(version):
    spec = importlib.util.spec_from_file_location(f"back_bypass_{version}", LIB / version / "back_bypass.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _scene(follower_y):
    objs = (Obj("parked", "vehicle", 0.0, 7.0, length_m=4.8, width_m=2.0),          # the blockage in the own lane
            Obj("far1", "vehicle", W + 0.6, 45.0, length_m=4.8, width_m=2.0),       # parked in the right lane, far on
            Obj("far2", "vehicle", W + 0.6, 50.5, length_m=4.8, width_m=2.0),
            Obj("lead", "vehicle", W, 40.0, length_m=4.5, width_m=1.9, vy=11.0),
            Obj("follower", "vehicle", W, follower_y, length_m=4.5, width_m=1.9, vy=12.0))
    return Scene(ego=Ego(0.0, Limits()), route_lane=straight_lane(0.0, W),
                 right=straight_lane(W, W, flow="same"), objects=objs)


def _gap(version, follower_y):
    m = _module(version)
    p = SimpleNamespace(**m.PARAMS)
    a = SimpleNamespace(side="right", entry_s=2.0, accel_mps2=3.5, speed_mps=13.0, return_s=1.0)
    sc = _scene(follower_y)
    ro = Rollout(sc.ego.limits)
    return m._pass_line(ro, sc, a, p) is not None, m.gap_open(ro, sc, a, p)


def test_far_parked_cars_do_not_close_the_line():
    assert _gap("v0025", -80.0)[0] is False
    assert _gap("v0026", -80.0)[0] is True


def test_same_way_gap():
    assert _gap("v0026", -80.0)[1] is True        # follower 6 s back
    assert _gap("v0026", -20.0)[1] is False       # follower 1.5 s back
