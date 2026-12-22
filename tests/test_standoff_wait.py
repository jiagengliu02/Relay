"""The standoff candidates of 12/17 (artifacts/runs/standoff v0010, v0013): `wait` gives the opposing lane back.

The car stands half in the opposing lane, beside a row of cones in its own lane; an oncoming car has
stopped nose to nose with it, and perception reports that car as still coming at a few m/s.
"""
import math

import pytest

from relay.paths import ARTIFACTS
from relay.library import Ego, Limits, Obj, Scene, load_library, straight_lane, unroll

ROOT = ARTIFACTS / "runs" / "standoff" / "library"
VERSIONS = [v for v in ("v0010", "v0013") if (ROOT / v).exists()]
pytestmark = pytest.mark.skipif(not VERSIONS, reason="standoff candidates not present")
L = Limits()
W = 3.5
OUT = 2.2            # the car's centre this far left of its own lane's centre


def _cones(y0=-3.0, y1=14.0):
    n = int((y1 - y0) / 2) + 1
    return [Obj(f"cone{i}", "static", OUT, y0 + 2 * i, length_m=0.4, width_m=0.4) for i in range(n)]


def _scene(objects):
    # the ego frame: x right, y forward; the own lane's centre is OUT to the right
    return Scene(ego=Ego(0.0, L), route_lane=straight_lane(OUT, W),
                 left=straight_lane(OUT - W, W, flow="opposing"), objects=tuple(objects))


def _oncoming(y=8.0, vy=-4.0):
    return Obj("car", "vehicle", -0.6, y, heading=math.pi, length_m=4.6, width_m=2.0, vx=0.0, vy=vy)


@pytest.fixture(scope="module", params=VERSIONS)
def lib(request):
    return load_library(ROOT / request.param)


def _sticks_out(x):
    # how far the body reaches past the own lane's left edge
    return (OUT - x) + 0.5 * L.width_m - 0.5 * W


def test_nose_to_nose_it_backs_out_first(lib):
    plan = unroll(lib["wait"], _scene(_cones() + [_oncoming()]), {})
    assert plan.ok and plan.path()[0] == "give_back"
    # one slice of at most 1.5 s of reversing, then it stands
    moving = [s for s in plan.samples if abs(s.speed) > 1e-3]
    assert moving and max(s.t for s in moving) - plan.t0 <= 1.5 + 0.6
    assert all(s.speed <= 1e-6 for s in plan.samples)            # never forward
    assert plan.samples[-1].y < -0.5


def test_beside_the_cones_it_reverses_straight(lib):
    plan = unroll(lib["wait"], _scene(_cones() + [_oncoming()]), {})
    # still alongside the cones after one slice: no steering into them
    assert max(abs(s.x) for s in plan.samples) < 0.05


def test_behind_the_cones_it_steers_back_in(lib):
    plan = unroll(lib["wait"], _scene(_cones(y0=4.0) + [_oncoming(y=12.0)]), {})
    assert plan.path()[0] == "give_back"
    assert _sticks_out(plan.samples[-1].x) < _sticks_out(0.0) - 0.1


def test_without_oncoming_traffic_it_just_waits(lib):
    plan = unroll(lib["wait"], _scene(_cones()), {})
    assert plan.path()[0] != "give_back"
    assert all(abs(s.speed) < 1e-3 for s in plan.samples)


def test_traffic_going_its_own_way_does_not_count(lib):
    away = Obj("car", "vehicle", -0.6, 10.0, length_m=4.6, width_m=2.0, vx=0.0, vy=6.0)
    plan = unroll(lib["wait"], _scene(_cones() + [away]), {})
    assert plan.path()[0] != "give_back"


def test_in_its_own_lane_it_just_waits(lib):
    sc = Scene(ego=Ego(0.0, L), route_lane=straight_lane(0.0, W), left=straight_lane(-W, W, flow="opposing"),
               objects=(Obj("car", "vehicle", -W, 8.0, heading=math.pi, length_m=4.6, width_m=2.0, vy=-4.0),))
    plan = unroll(lib["wait"], sc, {})
    assert plan.path()[0] != "give_back"


@pytest.mark.skipif(not (ROOT / "v0013").exists(), reason="v0013 not present")
def test_v0013_backs_out_of_a_touching_box_slowly_and_straight():
    """Boxes overlapping nose to nose: the onboard verifier forgives the contact only for a slow straight
    retreat that separates within a metre, so the reverse starts that way."""
    lib = load_library(ROOT / "v0013")
    touching = Obj("car", "vehicle", -0.6, 0.5 * L.length_m + 2.3 - 0.2, heading=math.pi, length_m=4.6,
                   width_m=2.0, vx=0.0, vy=0.0)
    plan = unroll(lib["wait"], _scene(_cones() + [touching]), {})
    assert plan.ok and plan.path()[0] == "give_back"
    first = [s for s in plan.samples if s.y > -1.0]
    assert first and max(abs(s.speed) for s in first) <= 1.5
    assert max(abs(s.x) for s in first) < 1e-3


@pytest.mark.skipif(not (ROOT / "v0015").exists(), reason="v0015 not present")
def test_v0015_back_gives_the_lane_back_like_wait():
    """The harness's attempt menu often offers back but not wait: back(side=right) half in the opposing
    lane reverses the same way, straight past the cones first, then back into the own lane."""
    lib = load_library(ROOT / "v0015")
    plan = unroll(lib["back"], _scene(_cones(y0=-3.0, y1=6.0) + [_oncoming(y=8.0, vy=0.0)]), {"side": "right"})
    assert plan.ok and "back_into_lane" in plan.path()
    beside = [s for s in plan.samples if s.y > -0.5 * L.length_m - 6.0 - 1.0]
    assert max(abs(s.x) for s in beside[:5]) < 0.05                 # straight while beside the cones
    assert _sticks_out(plan.samples[-1].x) < 0.0                   # ends back inside its own lane
    assert all(s.speed <= 1e-6 for s in plan.samples)
