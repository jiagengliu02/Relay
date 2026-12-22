"""Execution.reroll: the current step runs again from the live state."""
from pathlib import Path

import pytest

from relay.library import Ego, Limits, Obj, Scene, load_library, straight_lane
from relay.library.execute import Execution

ROOT = Path(__file__).resolve().parents[1] / "artifacts/runs/standoff/library"
pytestmark = pytest.mark.skipif(not (ROOT / "v0015").exists(), reason="v0015 not present")
L = Limits()
W = 3.5


def _scene(dx=0.0, dy=0.0, speed=0.0):
    """Ego frame (x right, y forward): own lane centred at dx, trailer 15 m ahead in it."""
    objs = (Obj("trailer", "static", dx, 15.0 + dy, length_m=3.0, width_m=1.8),)
    return Scene(ego=Ego(speed, L), route_lane=straight_lane(dx, W),
                 left=straight_lane(dx - W, W, flow="opposing"), objects=objs)


def test_reroll_restarts_current_step_from_live_state():
    lib = load_library(ROOT / "v0015")
    ex = Execution(lib["lane_bypass"], _scene(), {"side": "left"}, ranges=dict(lib.range_of("lane_bypass")))
    assert ex.plan.ok and "enter" in ex.plan.path()
    for _ in range(400):
        ex.tick(_scene(), 0.05)
        if ex.step == "enter":
            break
    assert ex.step == "enter"
    for _ in range(10):
        ex.tick(_scene(), 0.05)
    t = ex.t
    # the car lags: still near the lane centre, rolling at 1.5 m/s; enter runs again from there
    live = _scene(dx=0.2, dy=-0.5, speed=1.5)
    assert ex.reroll(live)
    assert ex.step == "enter" and ex.plan.t0 == pytest.approx(t)
    assert ex.plan.ok and ex.plan.path()[0] == "enter" and "pass_" in ex.plan.path()
    s0 = ex.plan.samples[0]
    assert abs(s0.x) < 0.2 and abs(s0.y) < 0.2 and s0.speed == pytest.approx(1.5, abs=0.3)


def test_reroll_without_a_running_step_does_nothing():
    lib = load_library(ROOT / "v0015")
    ex = Execution(lib["lane_bypass"], _scene(), {"side": "left"}, ranges=dict(lib.range_of("lane_bypass")))
    ex.t = ex.plan.t0 + ex.plan.duration + 1.0
    assert not ex.reroll(_scene())
