"""Closed-loop lane_bypass: give the borrowed lane back, wait on live perception, then pass.

The library under test is the hand-made 12/16 candidate (artifacts/runs/manual_yield).
"""
import math

import numpy as np
import pytest

from relay.paths import ARTIFACTS
from relay.library import Ego, Limits, Obj, Scene, load_library, straight_lane
from relay.library.closed_loop import simulate

LIB_DIR = ARTIFACTS / "runs" / "manual_yield" / "library" / "v0001"
pytestmark = pytest.mark.skipif(not LIB_DIR.exists(), reason="manual_yield library not present")
L = Limits()
OFF = 1.5            # the ego stands 1.5 m left of its route lane's centre: 0.75 m into the oncoming lane
T_GO = 12.0          # the oncoming car waits this long, then drives past


def _site():
    return [Obj("sign", "static", OFF, 6.0, length_m=3, width_m=1.8)] + [
        Obj(f"cone{i}", "static", OFF + 0.6, 9 + 2 * i, length_m=0.4, width_m=0.4) for i in range(4)]


def _oncoming(t):
    y = 11.0 if t < T_GO else 11.0 - 14.0 * (t - T_GO)
    v = 0.0 if t < T_GO else -14.0
    return Obj("car", "vehicle", OFF - 3.5, y, heading=math.pi, length_m=4.5, width_m=1.9, vy=v)


def _world(t):
    objs = _site()
    car = _oncoming(t)
    if car.y > -40:
        objs.append(car)
    return Scene(ego=Ego(0.0, L), route_lane=straight_lane(OFF, 3.5),
                 left=straight_lane(OFF - 3.5, 3.5, flow="opposing"), objects=tuple(objs))


@pytest.fixture(scope="module")
def lib():
    return load_library(LIB_DIR)


def test_standoff_gives_the_lane_back_waits_then_passes(lib):
    r = simulate(lib["lane_bypass"], _world, dict(side="left"), max_sec=60.0)
    steps = [t.dst for t in r.transitions]
    assert steps[0] == "give_back"
    assert "hold_gap" in steps and "enter" in steps and steps[-1] == "EXIT"
    assert steps.index("enter") > steps.index("hold_gap")
    assert r.status == "exit"
    # while the oncoming car went by, the ego was back inside its own lane
    for s in r.trace:
        if T_GO <= s.t <= T_GO + 2.0:
            assert abs(s.x - OFF) + 0.5 * L.width_m <= 0.5 * 3.5 + 0.05
    # it entered only after the car had passed the ego
    t_enter = next(t.t for t in r.transitions if t.dst == "enter")
    assert t_enter > T_GO + 11.0 / 14.0
    # and finished past the obstruction, back in its own lane
    assert r.trace[-1].y > 17.0 and abs(r.trace[-1].x - OFF) < 0.5


def test_no_give_back_while_the_oncoming_car_is_still_coming(lib):
    from dataclasses import replace
    from relay.library import unroll
    moving = _world(0.0)
    objs = tuple(replace(o, y=40.0, vy=-14.0) if o.id == "car" else o for o in moving.objects)
    plan = unroll(lib["lane_bypass"], replace(moving, objects=objs), dict(side="left"))
    assert "give_back" not in [t.dst for t in plan.transitions]


# ----------------------------------------------------------------------------- the bridge's hold hook
class _Orch:
    """Just enough of the harness orchestrator for Bridge.hold_tick."""

    def __init__(self, verifier=None):
        self.verifier = verifier
        self.verifier_threshold = 0.43
        self._recovery_hold = None

    @staticmethod
    def _info_to_pose(info):
        return info["pose"]

    @staticmethod
    def _local_plan_to_world(plan, pose):
        return np.c_[np.asarray(plan, dtype=np.float64), np.zeros(len(plan))]


class _RejectPass:
    """Rejects any trajectory that drives forward past the ego's position (the pass)."""

    def score(self, traj, info):
        return 0.0 if float(np.max(np.asarray(traj)[:, 1])) > 3.0 else 0.6


def _info(t):
    return {"timestamp": t, "pose": (0.0, 0.0, 0.0), "scene": _world(t)}


@pytest.fixture
def bridge(lib, monkeypatch):
    from relay.library import bridge as B
    monkeypatch.setattr(B, "scene_from_info", lambda info, privileged_info=None, limits=None: info["scene"])
    return B.Bridge(lib)


def _commit(bridge, orch, t=0.0):
    info = _info(t)
    traj, states = bridge._plan("lane_bypass_left", {}, info, None, 6)
    orch._recovery_hold = {"name": "lane_bypass_left", "states": states, "output_num_poses": 6,
                           "plan_dt_sec": 0.5, "start_ts": t, "execute_seconds": 4.0, "prog": 0}
    return info


def _drive(bridge, orch, until, stop=None):
    """Tick the hook at 20 Hz with the ego tracking the current plan ideally."""
    from relay.library.closed_loop import _compose
    ex = orch._recovery_hold["_relay_cl"]["ex"]
    frame = pose = (0.0, 0.0, 0.0)
    t = 0.0
    while t < until and not ex.done:
        t = round(t + 0.05, 2)
        smp = next((s for s in ex.plan.samples if s.t >= ex.t + 0.05 - 1e-9), ex.plan.samples[-1])
        pose = _compose(frame, smp.x, smp.y, smp.heading)
        info = {"timestamp": t, "pose": pose, "scene": _world(t).reframe(*pose, speed_mps=smp.speed)}
        bridge.hold_tick(orch, info, None)
        if ex.replanned:
            frame = pose
        if stop and stop(ex, t):
            return t, pose
    return None, pose


def test_hold_hook_matches_the_commit_and_replans_on_live_perception(bridge):
    orch = _Orch()
    info = _commit(bridge, orch)
    bridge.hold_tick(orch, info, None)
    hold = orch._recovery_hold
    assert "_relay_cl" in hold
    ex = hold["_relay_cl"]["ex"]
    assert ex.plan.transitions[0].dst == "give_back"
    # the committed hold now lasts the whole plan, not just its moving rows
    assert hold["execute_seconds"] >= 10.0
    entered, _ = _drive(bridge, orch, 40.0,
                        stop=lambda ex, t: ex.replanned and any(tr.dst == "enter" for tr in ex.plan.transitions))
    assert entered is not None and entered > T_GO
    assert hold["start_ts"] == pytest.approx(entered)
    _, pose = _drive(bridge, orch, 40.0)
    assert ex.status == "exit" and pose[1] > 17.0


def test_hold_hook_keeps_waiting_when_the_verifier_rejects_the_pass(bridge):
    orch = _Orch(verifier=_RejectPass())
    info = _commit(bridge, orch)
    bridge.hold_tick(orch, info, None)
    ex = orch._recovery_hold["_relay_cl"]["ex"]
    _drive(bridge, orch, T_GO + 6.0)
    assert ex.step in ("hold_gap", "stop_back", "give_back")
    assert "_relay_cl" in orch._recovery_hold
    assert ex.step == "hold_gap" and ex.t > T_GO + 3.0
    assert orch._recovery_hold["execute_seconds"] > 0.0


def test_back_bypass_does_not_give_the_lane_back(lib):
    from relay.library import unroll
    plan = unroll(lib["back_bypass"], _world(0.0), dict(side="left"))
    assert "give_back" not in plan.path()
