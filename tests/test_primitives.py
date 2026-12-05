"""Behaviour of the v0000 primitive library in synthetic scenes."""
import math

import numpy as np
import pytest

from relay.paths import RELAY_ROOT
from relay.library import (ABORT, EXIT, START, Arg, Edge, Ego, Limits, Obj, Primitive, Scene,
                              load_library, straight_lane, unroll)
from relay.library.closed_loop import simulate

LIB = load_library(RELAY_ROOT / "library" / "v0000")
L = Limits()
# construction site in the own lane: a sign vehicle 9.5 m ahead of the bumper, then a row of cones
SITE = [Obj("sign", "static", 0, 13.5, length_m=3, width_m=1.8)] + [
    Obj(f"cone{i}", "static", -0.6, 18 + 2 * i, length_m=0.4, width_m=0.4) for i in range(5)]
SITE_END = 26.2


def scene(speed=0.0, objects=(), left="opposing", right=None, lane_w=3.5):
    return Scene(ego=Ego(speed, L), route_lane=straight_lane(0, lane_w),
                 left=None if left is None else straight_lane(-lane_w, lane_w, flow=left),
                 right=None if right is None else straight_lane(lane_w, lane_w, flow=right),
                 objects=tuple(objects))


def end(plan):
    s = plan.samples[-1]
    return s.x, s.y, math.degrees(s.heading), s.speed


def test_library_has_the_recovery_menu():
    assert sorted(LIB.primitives) == ["back", "back_bypass", "brake", "creep", "creep_back",
                                      "lane_bypass", "lane_change", "swerve", "three_point", "wait"]


@pytest.mark.parametrize("name", sorted(LIB.primitives))
def test_plans_are_continuous_and_within_limits(name):
    sc = scene(6.0 if name in ("swerve", "lane_change") else 0.0, SITE if name == "lane_bypass" else (),
               left="same" if name == "lane_change" else "opposing", right="same")
    plan = LIB.plan(name, sc)
    assert plan.ok, plan.reason
    t = np.array([s.t for s in plan.samples])
    xy = np.array([[s.x, s.y] for s in plan.samples])
    assert np.allclose(np.diff(t), 0.05)
    assert np.linalg.norm(np.diff(xy, axis=0), axis=1).max() <= 15.0 * 0.05 + 1e-6
    assert max(abs(s.steer) for s in plan.samples) <= math.radians(L.max_steer_deg) + 1e-9
    if name in ("lane_bypass", "lane_change"):     # lane moves stay clear of the wheel and tyre limits
        assert max(abs(s.steer) for s in plan.samples) < math.radians(0.9 * L.max_steer_deg)
        lat = max(abs(s.speed ** 2 * math.tan(s.steer) / L.wheelbase_m) for s in plan.samples)
        assert lat <= 1.15 * L.lat_accel_mps2
    rows = plan.rows()
    assert len(rows["t"]) == math.ceil(len(plan.samples) / 10)
    assert plan.segments[0].t0 == 0.0 and abs(plan.segments[-1].t1 - plan.duration) < 1e-6


def test_brake_and_wait_end_at_rest():
    for name in ("brake", "wait"):
        assert end(LIB.plan(name, scene(8.0)))[3] == 0.0


def test_arguments_are_clipped_to_their_range():
    plan = LIB.plan("creep", scene(), dict(speed_mps=9.0, distance_m=50.0))
    assert plan.args == {"speed_mps": 2.0, "distance_m": 3.0}
    with pytest.raises(ValueError):
        LIB.plan("swerve", scene(6.0), dict(side="up"))
    with pytest.raises(ValueError):
        LIB.plan("creep", scene(), dict(sped=1.0))


def test_creep_stops_short_of_an_object():
    free = LIB.plan("creep", scene())
    blocked = LIB.plan("creep", scene(objects=[Obj("c", "static", 0, 5.5, length_m=1, width_m=1)]))
    assert end(blocked)[1] < end(free)[1]
    assert any(t.interrupt and t.guard == "obstacle_near" for t in blocked.transitions)
    none = LIB.plan("creep", scene(objects=[Obj("c", "static", 0, 3.6, length_m=1, width_m=1)]))
    assert none.status == "not_applicable"


@pytest.mark.parametrize("side,sign", [("left", -1), ("right", 1)])
def test_lateral_primitives_hit_the_requested_offset(side, sign):
    sw = LIB.plan("swerve", scene(6.0, right="same"), dict(side=side, lateral_m=2.0, dodge_s=1.5))
    assert end(sw)[0] == pytest.approx(sign * 2.0, abs=0.05) and abs(end(sw)[2]) < 0.5
    bk = LIB.plan("back", scene(right="same"), dict(side=side, lateral_m=0.75))
    assert end(bk)[0] == pytest.approx(sign * 0.75, abs=0.05) and end(bk)[1] < 0
    bb = LIB.plan("back_bypass", scene(right="same"), dict(side=side, lateral_m=1.5))
    assert end(bb)[0] == pytest.approx(sign * 1.5, abs=0.05) and abs(end(bb)[2]) < 0.5


def test_swerve_needs_speed_and_room():
    assert LIB.plan("swerve", scene(0.5), dict(side="left")).status == "not_applicable"
    assert LIB.plan("swerve", scene(6.0, left=None), dict(side="left", lateral_m=2.0)).status == "not_applicable"
    # 2.5 m sideways in 0.8 s at 12 m/s is beyond the tyres
    assert LIB.plan("swerve", scene(12.0), dict(side="left", lateral_m=2.5, dodge_s=0.8)).status == "not_applicable"


def test_three_point_reverses_heading():
    assert abs(abs(end(LIB.plan("three_point", scene()))[2]) - 180.0) < 6.0


def test_lane_change_only_into_a_free_same_direction_lane():
    assert LIB.plan("lane_change", scene(5.0, left="opposing"), dict(side="left")).status == "not_applicable"
    ok = LIB.plan("lane_change", scene(5.0, left="same"), dict(side="left"))
    assert ok.ok and end(ok)[0] == pytest.approx(-3.5, abs=0.02)
    beside = [Obj("car", "vehicle", -3.5, 2.0, vy=5.0)]
    assert LIB.plan("lane_change", scene(5.0, beside, left="same"), dict(side="left")).status == "not_applicable"


def test_lane_bypass_passes_the_whole_obstruction_and_returns():
    plan = LIB.plan("lane_bypass", scene(objects=SITE, lane_w=2.75), dict(side="left"))
    assert plan.ok and plan.path() == ["wait", "enter", "pass_", "return_", "settle"]
    x, y, heading, _ = end(plan)
    assert abs(x) < 0.02 and abs(heading) < 0.5 and y > SITE_END + 0.5 * L.length_m
    # never closer than the side margin to any obstacle while beside it
    for s in plan.samples:
        for o in SITE:
            if abs(s.y - o.y) < 0.5 * (L.length_m + o.length_m):
                assert abs(s.x - o.x) - 0.5 * (L.width_m + o.width_m) >= 0.3


def test_lane_bypass_waits_for_oncoming_traffic_then_goes():
    car = [Obj("car", "vehicle", -2.75, 60, heading=math.pi, vy=-14)]
    plan = LIB.plan("lane_bypass", scene(objects=SITE + car, lane_w=2.75), dict(side="left"))
    assert plan.ok
    enter_t = next(s.t0 for s in plan.segments if s.step == "enter")
    assert enter_t > 60 / 14          # the car has gone by


def test_lane_bypass_gives_up_without_a_gap():
    flow = [Obj(f"car{i}", "vehicle", -2.75, 40 + 70 * i, heading=math.pi, vy=-14) for i in range(12)]
    plan = LIB.plan("lane_bypass", scene(objects=SITE + flow, lane_w=2.75), dict(side="left"))
    assert plan.status == "abort" and "gap" in plan.reason and plan.path() == ["wait"]


def test_lane_bypass_backs_off_when_stopped_too_close():
    close = [Obj("sign", "static", 0, 6.5, length_m=3, width_m=1.8)]
    plan = LIB.plan("lane_bypass", scene(objects=close, lane_w=2.75), dict(side="left"))
    assert plan.ok and plan.path()[:3] == ["wait", "back_off", "wait"]


def test_lane_bypass_is_not_offered_without_a_lane_or_an_obstruction():
    assert "lane_bypass" not in LIB.menu(scene(objects=SITE, left=None))
    assert "lane_bypass" not in LIB.menu(scene())
    assert "lane_bypass" in LIB.menu(scene(objects=SITE))


def _world(extra=lambda t: []):
    return lambda t: Scene(ego=Ego(0.0, L), route_lane=straight_lane(0, 2.75),
                           left=straight_lane(-2.75, 2.75, flow="opposing"),
                           objects=tuple(SITE + extra(t)))


def test_runtime_gives_way_to_a_car_that_appears_after_the_commit():
    late = lambda t: [Obj("car", "vehicle", -2.75, 45 - 14 * (t - 1.0), heading=math.pi, vy=-14)] if t >= 1.0 else []
    r = simulate(LIB["lane_bypass"], _world(late), dict(side="left"))
    assert r.status == "exit"
    assert any(t.interrupt and t.guard == "gap_lost" and t.dst == "give_way" for t in r.transitions)
    # it stayed inside its own lane while the car went by
    for s in r.trace:
        if 1.0 <= s.t <= 1.0 + 45 / 14:
            assert abs(s.x) + 0.5 * L.width_m <= 0.5 * 2.75 + 0.25


def test_runtime_keeps_passing_when_the_obstruction_turns_out_longer():
    more = lambda t: [Obj(f"late{i}", "static", -0.6, 30 + 2 * i, length_m=0.4, width_m=0.4) for i in range(6)] if t >= 3 else []
    short = simulate(LIB["lane_bypass"], _world(), dict(side="left"))
    long = simulate(LIB["lane_bypass"], _world(more), dict(side="left"))
    assert long.status == "exit" and long.trace[-1].y > short.trace[-1].y + 5.0


def test_graph_validation_rejects_malformed_primitives():
    def a(ro, scene, a_, p):
        ro.drive(0.0, duration=0.5)

    with pytest.raises(ValueError):       # step without a way out
        Primitive("x", "", [], {}, [Edge(START, a)])
    with pytest.raises(ValueError):       # nothing leaves START
        Primitive("x", "", [], {}, [Edge(a, EXIT)])
    with pytest.raises(ValueError):       # range outside envelope
        Arg("v", "m/s", range=(0, 5), envelope=(1, 4))
    loop = Primitive("x", "", [], {}, [Edge(START, a), Edge(a, a)])
    assert unroll(loop, scene()).status == "abort"      # endless self-loop is cut off


def test_a_sideways_move_is_stretched_to_what_the_wheels_allow():
    """From rest a 2.75 m move cannot be done in 1 s; the plan takes longer instead of cheating."""
    plan = LIB.plan("lane_bypass", scene(objects=SITE, lane_w=2.75), dict(side="left", entry_s=1.0))
    enter = next(s for s in plan.segments if s.step == "enter")
    assert plan.ok and enter.t1 - enter.t0 > 1.5
