"""The merged lane_bypass / back_bypass of the hand-made 12/16 candidate (artifacts/runs/manual_yield v0002)."""
import math

import numpy as np
import pytest

from relay.paths import ARTIFACTS
from relay.library import Ego, Limits, Obj, Scene, load_library, straight_lane, unroll
from relay.library.closed_loop import simulate

LIB_DIR = ARTIFACTS / "runs" / "manual_yield" / "library" / "v0002"
pytestmark = pytest.mark.skipif(not LIB_DIR.exists(), reason="manual_yield v0002 not present")
L = Limits()
W = 3.5


def _site(y0=6.0, x=0.0):
    return [Obj("sign", "static", x, y0, length_m=3, width_m=1.8)] + [
        Obj(f"cone{i}", "static", x + 0.6, y0 + 3 + 2 * i, length_m=0.4, width_m=0.4) for i in range(4)]


def _scene(objects, ego_x=0.0, left=True):
    return Scene(ego=Ego(0.0, L), route_lane=straight_lane(-ego_x, W),
                 left=straight_lane(-ego_x - W, W, flow="opposing") if left else None, objects=tuple(objects))


@pytest.fixture(scope="module")
def lib():
    return load_library(LIB_DIR)


def _passes(plan, past_y):
    s = plan.samples[-1]
    return plan.status == "exit" and "enter" in plan.path() and s.y > past_y and abs(s.x) < 0.6


def test_free_lane_passes_at_speed(lib):
    plan = unroll(lib["lane_bypass"], _scene(_site(12.0)), dict(side="left"))
    assert _passes(plan, 20.0)
    assert max(s.speed for s in plan.samples) >= 9.5


def test_too_close_reverses_until_it_can_swing_out(lib):
    plan = unroll(lib["lane_bypass"], _scene(_site(4.8)), dict(side="left"))
    assert plan.path()[0] == "make_room" and _passes(plan, 12.0)
    assert min(s.y for s in plan.samples) < -0.4


def test_cones_reaching_into_the_borrowed_lane_do_not_close_it(lib):
    # the cone row reaches 0.6 m past the lane line into the oncoming lane
    cones = [Obj(f"c{i}", "static", -W / 2 - 0.4, 12 + 2 * i, length_m=0.4, width_m=0.4) for i in range(5)]
    plan = unroll(lib["lane_bypass"], _scene(_site(12.0) + cones), dict(side="left"))
    assert _passes(plan, 22.0)
    # it passed left of the cones with room to spare
    for s in plan.samples:
        if 11.0 <= s.y <= 22.0:
            assert s.x + 0.5 * L.width_m <= -W / 2 - 0.4 - 0.2 - 0.3


def test_parked_cars_at_the_far_edge_do_not_close_it(lib):
    parked = [Obj(f"p{i}", "vehicle", -W - 2.3, 20 + 7 * i, heading=math.pi + 0.08, length_m=4.7, width_m=2.0)
              for i in range(3)]
    plan = unroll(lib["lane_bypass"], _scene(_site(12.0) + parked), dict(side="left"))
    assert _passes(plan, 20.0)


def test_a_car_standing_in_the_borrowed_lane_is_waited_for(lib):
    car = Obj("car", "vehicle", -W, 25.0, heading=math.pi, length_m=4.6, width_m=1.9)
    plan = unroll(lib["lane_bypass"], _scene(_site(12.0) + [car]), dict(side="left"))
    assert "enter" not in plan.path() and plan.status == "exit" and plan.path()[0] == "hold"


def test_oncoming_traffic_is_waited_out(lib):
    car = Obj("car", "vehicle", -W, 60.0, heading=math.pi, length_m=4.6, width_m=1.9, vy=-12.0)
    plan = unroll(lib["lane_bypass"], _scene(_site(12.0) + [car]), dict(side="left"))
    assert _passes(plan, 20.0)
    t_enter = next(t.t for t in plan.transitions if t.dst == "enter")
    assert t_enter > 60.0 / 12.0 - 3.0


def test_standoff_gives_the_lane_back_then_passes_on_live_perception(lib):
    off, t_go = 1.5, 12.0

    def world(t):
        y = 11.0 if t < t_go else 11.0 - 14.0 * (t - t_go)
        objs = _site(6.0, off) + ([Obj("car", "vehicle", off - W, y, heading=math.pi, length_m=4.5, width_m=1.9,
                                        vy=0.0 if t < t_go else -14.0)] if y > -40 else [])
        return Scene(ego=Ego(0.0, L), route_lane=straight_lane(off, W),
                     left=straight_lane(off - W, W, flow="opposing"), objects=tuple(objs))

    r = simulate(lib["lane_bypass"], world, dict(side="left"), max_sec=60.0)
    steps = [t.dst for t in r.transitions]
    assert steps[0] == "give_back" and "enter" in steps and r.status == "exit"
    t_enter = next(t.t for t in r.transitions if t.dst == "enter")
    assert t_enter > t_go + 11.0 / 14.0
    assert r.trace[-1].y > 17.0 and abs(r.trace[-1].x - off) < 0.6


def test_without_a_lane_it_reverses_and_shifts_around(lib):
    wide = Scene(ego=Ego(0.0, L), route_lane=straight_lane(-1.2, 6.0), left=None,
                 objects=(Obj("sign", "static", 0.0, 3.2, length_m=2, width_m=1.8),))
    plan = unroll(lib["lane_bypass"], wide, dict(side="left"))
    assert "pull_around" in plan.path() and plan.status == "exit"


def test_back_bypass_is_the_same_primitive(lib):
    a, b = lib["lane_bypass"], lib["back_bypass"]
    assert [e.dst_name for e in a.edges] == [e.dst_name for e in b.edges]
    for scene in (_scene(_site(12.0)), _scene(_site(4.8))):
        pa, pb = unroll(a, scene, dict(side="left")), unroll(b, scene, dict(side="left"))
        assert pa.path() == pb.path() and np.allclose(pa.rows()["xy"], pb.rows()["xy"])


def test_the_candidate_batch_gets_one_length_and_the_hold_still_gets_the_whole_plan(lib, monkeypatch):
    """The harness stacks every candidate into one array: a long lane_bypass next to a 1 s brake
    used to raise there and throw the whole recovery away (12/16 CARLA: 62% of recoveries)."""
    import types
    from relay.library import bridge as B
    car = Obj("car", "vehicle", -W, 60.0, heading=math.pi, length_m=4.6, width_m=1.9, vy=-12.0)
    info = {"scene": _scene(_site(12.0) + [car])}
    monkeypatch.setattr(B, "scene_from_info", lambda info, privileged_info=None, limits=None: info["scene"])
    b = B.Bridge(lib)

    def materialize_recovery_primitive(**kw):
        raise AssertionError("the library answers these")

    def get_primitive_proposals_and_scores(info, privileged_info, output_num_poses, **_):
        out = [module.materialize_recovery_primitive(primitive_name=k, info=info, privileged_info=None,
                                                     output_num_poses=20)
               for k in ("brake", "lane_bypass_left", "creep_back")]
        return np.stack([o[0] for o in out]), None, ["brake", "lane_bypass_left", "creep_back"], [o[1] for o in out]

    module = types.SimpleNamespace(materialize_recovery_primitive=materialize_recovery_primitive,
                                   get_primitive_proposals_and_scores=get_primitive_proposals_and_scores)
    B.patch_module(module, b)
    whole = b.materialize(primitive_name="lane_bypass_left", info=info, output_num_poses=20)
    assert len(whole[0]) > 20                                   # the plan itself is long ...
    proposals, _, names, states = module.get_primitive_proposals_and_scores(info, None, 20)
    assert proposals.shape[1] == 20                             # ... but the batch stacks
    # outside the batch, plans come back whole again
    assert len(b.materialize(primitive_name="lane_bypass_left", info=info, output_num_poses=20)[0]) == len(whole[0])
    # a commit of the cut plan is matched to its arguments, so closed-loop execution takes the whole plan over
    assert b._match_committed("lane_bypass_left", states[1]) is not None
