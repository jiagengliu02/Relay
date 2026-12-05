"""Closed-loop proxy rollouts of the v0000 library (needs the calibrated vehicle)."""
import math

import pytest

from relay.library import Ego, Limits, Obj, Scene, load_library, straight_lane
from relay.paths import ARTIFACTS, RELAY_ROOT
from relay.sim.proxy_env import run
from relay.sim.vehicle import Vehicle

PROXY = ARTIFACTS / "proxy"
pytestmark = pytest.mark.skipif(not (PROXY / "speed_model.npz").exists(), reason="proxy not calibrated")

LIB = load_library(RELAY_ROOT / "library" / "v0000")
L = Limits()
SITE = [Obj("sign", "static", 0, 13.5, length_m=3, width_m=1.8)] + [
    Obj(f"cone{i}", "static", -0.6, 18 + 2 * i, length_m=0.4, width_m=0.4) for i in range(5)]


@pytest.fixture(scope="module")
def vehicle():
    return Vehicle.load(PROXY)


def world(objects=(), extra=lambda t: [], lane_w=3.5, left="opposing", right=None):
    def at(t):
        return Scene(ego=Ego(0.0, L), route_lane=straight_lane(0, lane_w),
                     left=None if left is None else straight_lane(-lane_w, lane_w, flow=left),
                     right=None if right is None else straight_lane(lane_w, lane_w, flow=right),
                     objects=tuple(list(objects) + extra(t)))
    return at


def test_brake_stops_the_car(vehicle):
    ep = run(LIB["brake"], world(), vehicle=vehicle, speed=8.0)
    assert ep.outcome == "success" and abs(ep.ticks[-1].speed) < 0.3
    assert 3.0 < ep.ticks[-1].y < 14.0 and abs(ep.ticks[-1].x) < 0.05


def test_creep_moves_forward_about_the_planned_distance(vehicle):
    ep = run(LIB["creep"], world(), dict(speed_mps=1.5, distance_m=3.0), vehicle=vehicle)
    assert ep.outcome == "success"
    assert 1.5 < ep.ticks[-1].y < 5.0


def test_creep_back_reverses(vehicle):
    ep = run(LIB["creep_back"], world(), dict(distance_m=2.5), vehicle=vehicle)
    assert ep.outcome == "success" and ep.ticks[-1].y < -1.0
    assert any(k.reverse for k in ep.ticks)


def test_lane_bypass_passes_the_site_and_returns(vehicle):
    ep = run(LIB["lane_bypass"], world(SITE), dict(side="left"), vehicle=vehicle)
    assert ep.outcome == "success", (ep.status, ep.reason)
    assert ep.ticks[-1].y > 30.0 and abs(ep.ticks[-1].x) < 0.6          # past the cones, back in lane
    assert min(k.x for k in ep.ticks) < -2.5                            # it did use the other lane
    err = ep.tracking_error()
    assert err["across_m"] < 1.0 and err["heading_deg"] < 12.0


def test_lane_bypass_waits_for_oncoming_traffic(vehicle):
    car = lambda t: [Obj("car", "vehicle", -3.5, 60 - 12 * t, heading=math.pi, vy=-12)] if 60 - 12 * t > -10 else []
    ep = run(LIB["lane_bypass"], world(SITE, car), dict(side="left"), vehicle=vehicle)
    free = run(LIB["lane_bypass"], world(SITE), dict(side="left"), vehicle=vehicle)
    assert ep.outcome == "success" and ep.duration > free.duration + 2.0


def test_an_object_perception_has_not_found_is_still_hit(vehicle):
    hidden = Obj("hidden", "static", -3.5, 22.0, length_m=4.5, width_m=2.0)
    seen = run(LIB["lane_bypass"], world(SITE), dict(side="left"), vehicle=vehicle)
    assert seen.outcome == "success"
    ep = run(LIB["lane_bypass"], world(SITE), dict(side="left"), vehicle=vehicle, truth=world(SITE + [hidden]))
    assert ep.outcome == "collision" and ep.hit == "hidden" and ep.status == "cut"


def test_leaving_the_lanes_ends_the_rollout(vehicle):
    # no lane on the left: a swerve to the left must be refused, a lane change is not applicable
    ep = run(LIB["lane_change"], world(left=None), dict(side="left"), vehicle=vehicle, speed=6.0)
    assert ep.outcome == "stall" and ep.status == "not_applicable"
    wide = run(LIB["swerve"], world(left=None, lane_w=2.4), dict(side="left", lateral_m=1.5), vehicle=vehicle, speed=8.0)
    assert wide.outcome in ("stall", "off_road")


@pytest.mark.parametrize("name", sorted(LIB.primitives))
def test_every_primitive_runs_closed_loop(vehicle, name):
    moving = name in ("swerve", "lane_change")
    ep = run(LIB[name], world(SITE if name == "lane_bypass" else (), left="same" if name == "lane_change" else "opposing",
                              right="same", lane_w=3.5),
             vehicle=vehicle, speed=6.0 if moving else 0.0)
    assert ep.outcome == "success", (name, ep.status, ep.reason, ep.tracking_error())
