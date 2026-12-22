"""lane_bypass iso v0021: time windows per oncoming car, phantom at 170 m (radars at 200 m), flying start."""
import importlib.util
import math
from types import SimpleNamespace

import pytest

from relay.paths import ARTIFACTS
from relay.library import Ego, Limits, Obj, Scene, straight_lane, load_library
from relay.library.rollout import Rollout

ISO = ARTIFACTS / "runs" / "iso" / "library" / "v0021"
pytestmark = pytest.mark.skipif(not ISO.exists(), reason="iso v0021 not present")


def _mod():
    spec = importlib.util.spec_from_file_location("lane_bypass_iso_v0021", ISO / "lane_bypass.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    lib = load_library(ISO)
    a = lib["lane_bypass"].bind({"side": "left"}, lib.range_of("lane_bypass"))
    return m, a


def _scene(room, works_len, objs=()):
    """Ego at the origin heading +y; the works start ``room`` m ahead of its front bumper."""
    front = 0.5 * Limits().length_m
    return Scene(ego=Ego(0.0, Limits()), route_lane=straight_lane(0.0, 3.0),
                 left=straight_lane(-3.0, 3.0, flow="opposing"),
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
    far = Obj("next", "vehicle", -3.0, 160.0, heading=math.pi, length_m=4.7, width_m=2.0, vy=-14.0)
    assert m.gap_open(Rollout(Limits()), _scene(6.0, 1.0, [far]), a, _p(m, phantom_range_m=400.0))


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
    assert 3.0 < d < 16.0
    probe = ro.fork()
    probe.follow(sc.route_lane.center, a.speed_mps, distance=d, accel=a.accel_mps2)
    assert probe.speed > 4.0
    assert m.entry_clears(probe, sc, a, p)


def test_backs_up_only_with_the_room_behind_free():
    m, a = _mod()
    p = _p(m)
    assert m.want_run_up(Rollout(Limits()), _scene(5.0, 1.0), a, p)
    queued = Obj("queued", "vehicle", 0.0, -2.45 - 3.0 - 2.35, length_m=4.7, width_m=2.0)
    assert not m.want_run_up(Rollout(Limits()), _scene(5.0, 1.0, [queued]), a, p)
    coming = Obj("coming", "vehicle", 0.0, -40.0, length_m=4.7, width_m=2.0, vy=8.0)
    assert not m.want_run_up(Rollout(Limits()), _scene(5.0, 1.0, [coming]), a, p)


def test_launch_abort_stops_short_of_the_works():
    m, a = _mod()
    sc = _scene(13.0, 1.0)
    p = _p(m)
    ro = Rollout(Limits(), speed=10.0)
    m.launch_abort(ro, sc, a, p)
    assert abs(ro.speed) < 0.3
    assert m._room_ahead(ro, sc, p) > 0.0
