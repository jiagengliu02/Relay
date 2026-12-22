"""lane_bypass iso v0037: v0029 with seen oncoming cars judged at no less than the unseen car's speed."""
import importlib.util
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from relay.paths import ARTIFACTS
from relay.library import Ego, Limits, Obj, Scene, straight_lane, load_library
from relay.library.rollout import Rollout

ISO = ARTIFACTS / "runs" / "iso" / "library" / "v0037"
pytestmark = pytest.mark.skipif(not ISO.exists(), reason="iso v0037 not present")


def _mod():
    spec = importlib.util.spec_from_file_location("lane_bypass_iso_v0037", ISO / "lane_bypass.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    lib = load_library(ISO)
    a = lib["lane_bypass"].bind({"side": "left"}, lib.range_of("lane_bypass"))
    return m, a


def _scene(room, works_len, objs=()):
    """Ego at the origin heading +y; the works start ``room`` m ahead of its front bumper."""
    front = 0.5 * Limits().length_m
    return Scene(ego=Ego(0.0, Limits()), route_lane=straight_lane(0.0, 3.0, length_m=400.0),
                 left=straight_lane(-3.0, 3.0, flow="opposing", length_m=400.0),
                 objects=(Obj("works", "static", 0.0, front + room + 0.5 * works_len,
                              length_m=works_len, width_m=2.0),) + tuple(objs))


def _p(m, **over):
    return SimpleNamespace(**{**m.PARAMS, **over})


def test_car_already_past_does_not_hold_the_start():
    m, a = _mod()
    # tail 1 m behind the ego's rear, going away at 14 m/s: gone long before the car moves out
    past = Obj("past", "vehicle", -3.0, -2.45 - 1.0 - 2.35, heading=math.pi, length_m=4.7, width_m=2.0, vy=-14.0)
    assert m.gap_open(Rollout(Limits()), _scene(6.0, 1.0, [past]), a, _p(m, phantom_range_m=400.0))


def test_car_alongside_the_works_still_holds_the_start():
    m, a = _mod()
    # nose at the works' far end, 14 m/s: still beside the car's entry point when it moves out
    beside = Obj("beside", "vehicle", -3.0, 30.0, heading=math.pi, length_m=4.7, width_m=2.0, vy=-14.0)
    assert not m.gap_open(Rollout(Limits()), _scene(6.0, 1.0, [beside]), a, _p(m, phantom_range_m=400.0))


def test_next_car_close_behind_closes_the_gap():
    m, a = _mod()
    nxt = Obj("next", "vehicle", -3.0, 70.0, heading=math.pi, length_m=4.7, width_m=2.0, vy=-14.0)
    assert not m.gap_open(Rollout(Limits()), _scene(6.0, 1.0, [nxt]), a, _p(m, phantom_range_m=400.0))
    far = Obj("next", "vehicle", -3.0, 230.0, heading=math.pi, length_m=4.7, width_m=2.0, vy=-14.0)
    assert m.gap_open(Rollout(Limits()), _scene(6.0, 1.0, [far]), a, _p(m, phantom_range_m=400.0))


def test_a_slow_car_seen_coming_may_speed_up():
    m, a = _mod()
    # v0037: 160 m out at 14 m/s would clear the stretch in time, but not if it speeds up to 25 m/s
    slow = Obj("slow", "vehicle", -3.0, 130.0, heading=math.pi, length_m=4.7, width_m=2.0, vy=-14.0)
    assert not m.gap_open(Rollout(Limits()), _scene(6.0, 1.0, [slow]), a, _p(m, phantom_range_m=400.0))


def test_a_car_just_spawned_far_out_cannot_close_the_gap_at_once():
    m, a = _mod()
    # v0037: 150 m out at 3 m/s it reaches 25 m/s only after 3.7 s at 6 m/s2 (at full speed at once -- seen_accel 0 -- it would close the gap)
    spawned = Obj("spawned", "vehicle", -3.0, 150.0, heading=math.pi, length_m=4.7, width_m=2.0, vy=-3.0)
    assert m.gap_open(Rollout(Limits()), _scene(6.0, 1.0, [spawned]), a, _p(m, phantom_range_m=400.0))
    assert not m.gap_open(Rollout(Limits()), _scene(6.0, 1.0, [spawned]), a, _p(m, phantom_range_m=400.0, seen_accel_mps2=0.0))


def test_flying_start_needs_a_shorter_view_than_a_standing_one():
    m, a = _mod()
    sc = _scene(16.0, 1.0)
    p = _p(m)
    ro = Rollout(Limits())
    standing = m._view_needed(ro, sc, a, p)
    flying = m._view_needed(ro, sc, a, p, plan=m._launch)
    assert flying < standing - 5.0


def test_flying_start_swings_out_clear_of_the_works():
    m, a = _mod()
    sc = _scene(16.0, 1.0)
    p = _p(m)
    ro = Rollout(Limits())
    d = m._swing_distance(ro, sc, a, p)
    assert 1.0 < d < 16.0             # v0037: on the min line the move out must be done by the works, so earlier
    probe = ro.fork()
    probe.follow(sc.route_lane.center, a.speed_mps, distance=d, accel=a.accel_mps2)
    assert probe.speed > 4.0
    assert m.entry_clears(probe, sc, a, p)


def test_backs_up_only_with_the_room_behind_free():
    m, a = _mod()
    p = _p(m)
    # v0037: a short obstruction is best passed from a stand; a long one from a run-up
    assert m.want_run_up(Rollout(Limits()), _scene(5.0, 20.0), a, p)
    queued = Obj("queued", "vehicle", 0.0, -2.45 - 3.0 - 2.35, length_m=4.7, width_m=2.0)
    assert not m.want_run_up(Rollout(Limits()), _scene(5.0, 20.0, [queued]), a, p)
    coming = Obj("coming", "vehicle", 0.0, -40.0, length_m=4.7, width_m=2.0, vy=8.0)
    assert not m.want_run_up(Rollout(Limits()), _scene(5.0, 20.0, [coming]), a, p)


def test_launch_abort_stops_short_of_the_works():
    m, a = _mod()
    sc = _scene(13.0, 1.0)
    p = _p(m)
    ro = Rollout(Limits(), speed=10.0)
    m.launch_abort(ro, sc, a, p)
    assert abs(ro.speed) < 0.3
    assert m._room_ahead(ro, sc, p) > 0.0


def test_narrow_obstruction_is_still_passed_on_the_lane_centre():
    m, a = _mod()
    sc = _scene(6.0, 1.0)
    line = m._line(Rollout(Limits()), sc, a, _p(m))
    _, off = sc.route_lane.center.project(line.point_at(line.project((0.0, 10.0))[0]))
    assert abs(off + 3.0) < 0.05


def test_something_standing_on_the_pass_line_closes_the_gap():
    m, a = _mod()
    cone = Obj("cone", "static", -3.0, 20.0, length_m=0.5, width_m=0.5)
    assert not m.gap_open(Rollout(Limits()), _scene(6.0, 1.0, [cone]), a, _p(m, phantom_range_m=400.0))
    beyond = Obj("cone", "static", -4.9, 20.0, length_m=0.5, width_m=0.5)
    assert m.gap_open(Rollout(Limits()), _scene(6.0, 1.0, [beyond]), a, _p(m, phantom_range_m=400.0))


def test_sharper_moves_spend_less_time_in_the_borrowed_lane():
    m, a = _mod()
    sc = _scene(6.0, 6.0)
    ro = Rollout(Limits())
    need7, _, _, t_in7, _ = m._borrow_w(ro, sc, a, _p(m))
    need4, _, _, t_in4, _ = m._borrow_w(ro, sc, a, _p(m, plan_lat_accel_mps2=None))
    assert need7 - t_in7 < need4 - t_in4 - 0.3


def test_view_on_a_bend_stops_where_the_lane_leaves_the_radar_band():
    m, a = _mod()
    from relay.library.geometry import Polyline
    import math
    p = _p(m, view_lateral_m=15.0)
    # opposing lane bending left with radius 120 m from 20 m ahead
    pts = [(-3.0, y) for y in range(-30, 21, 2)]
    R = 120.0
    for k in range(1, 80):
        th = k * 2.0 / R
        pts.append((-3.0 - R + R * math.cos(th), 20.0 + R * math.sin(th)))
    lane = replace(_scene(6.0, 1.0).lane("left"), center=Polyline(pts))
    ro = Rollout(Limits())
    v = m._visible(ro, None, lane, p)
    assert 40.0 < v < 90.0
    straight = _scene(6.0, 1.0).lane("left")
    assert m._visible(ro, None, straight, p) >= min(p.phantom_range_m, straight.center.length - 40.0) - 2.0


def test_no_flying_start_from_a_crooked_car():
    m, a = _mod()
    p = _p(m)
    sc = _scene(25.0, 1.0)
    ro = Rollout(Limits(), heading=math.radians(20.0))
    assert not m.launch_ready(ro, sc, a, p)


def test_standing_returns_close_ahead_cut_the_watched_lane_short():
    m, a = _mod()
    p = _p(m)
    sc = _scene(6.0, 1.0)
    lane = sc.lane("left")
    ro = Rollout(Limits())
    open_view = m._visible(ro, sc, lane, p)
    # a wall of returns 8 m ahead from 1 m left of the centre line to the right: the far lane (3 m left) hides
    # beyond 3 / (1 / 5.6) ~ 17 m
    wall = tuple((x * 0.25 - 1.0, 8.0) for x in range(12))
    shaded = m._visible(ro, replace(sc, occluders=wall), lane, p)
    assert open_view > 150.0 and p.near_cover_m - 2.0 <= shaded <= p.near_cover_m + 2.0   # the near stretch is watched
    assert m._visible(ro, replace(sc, occluders=()), lane, p) == open_view


def test_run_up_is_not_dropped_for_a_slow_car_that_may_only_later_speed_up():
    m, a = _mod()
    # v0037: a car just spawned 120 m out at 4 m/s; during the run-up it is held at its speed now (the run-up can
    # still brake in the own lane), while moving out at the swing point still bounds its speed-up (swing_go)
    o = Obj("spawned", "vehicle", -3.0, 120.0, heading=math.pi, length_m=4.7, width_m=2.0, vy=-4.0)
    sc = _scene(16.0, 1.0, [o])
    p = _p(m, phantom_range_m=400.0)
    assert not m.launch_lost(Rollout(Limits()), sc, a, p)
    assert not m.gap_open(Rollout(Limits()), sc, a, p, phantom=False, plan=m._launch)
    near = Obj("near", "vehicle", -3.0, 60.0, heading=math.pi, length_m=4.7, width_m=2.0, vy=-14.0)
    assert m.launch_lost(Rollout(Limits()), _scene(16.0, 1.0, [near]), a, p)
