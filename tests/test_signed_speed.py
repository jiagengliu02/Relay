"""RELAY_SIGNED_SPEED + library v0020: give_back re-planned every half second while reversing.

``ego_velo`` has no sign, so the bridge used to hand a reversing car to the library as rolling
forward; v0019's give_back then braked and started its straight stretch over on every re-roll and
never steered back into the own lane (c18 0020 r0, 12/17).
"""
import math

import numpy as np
import pytest

from relay.paths import ARTIFACTS
from relay.library import Ego, Limits, Obj, Scene, load_library, straight_lane
from relay.library.bridge import _signed
from relay.library.execute import Execution

LIB = ARTIFACTS / "runs" / "standoff" / "library"
pytestmark = pytest.mark.skipif(not (LIB / "v0020").exists(), reason="v0020 not present")
L = Limits()
W = 3.0


def _scene(x, y, heading, speed):
    """Ego in the oncoming lane beside a blockage that ends 6 m ahead; an oncoming car waits 9 m ahead."""
    objs = [Obj("sign", "static", 0.3, 9.0, length_m=1.0, width_m=1.8),
            Obj("mustang", "vehicle", -W, 15.0, heading=math.pi, length_m=4.7, width_m=1.9)]
    world = Scene(ego=Ego(0.0, L), route_lane=straight_lane(0.0, W),
                  left=straight_lane(-W, W, flow="opposing"), objects=tuple(objs))
    return world.reframe(x, y, heading, speed_mps=speed)


def _loop(version, signed):
    lib = load_library(LIB / version)
    x, y, h, v = -W, 0.0, 0.0, 0.0
    for _ in range(16):                                         # 8 s of re-rolls every 0.5 s
        ex = Execution(lib["lane_bypass"], _scene(x, y, h, v if signed else abs(v)), {"side": "left"},
                       ranges=dict(lib.range_of("lane_bypass")))
        s = min(ex.plan.samples, key=lambda q: abs(q.t - ex.plan.t0 - 0.5))
        x, y, h = x + s.x * math.cos(h) + s.y * math.sin(h), y - s.x * math.sin(h) + s.y * math.cos(h), h + s.heading
        v = s.speed
    return x, y


def test_v0019_unsigned_crawls_in_the_oncoming_lane():
    x, y = _loop("v0019", signed=False)
    assert x < -2.0


def test_v0020_signed_returns_to_own_lane():
    x, y = _loop("v0020", signed=True)
    assert x > -1.2


def test_signed_helper(monkeypatch):
    lib = load_library(LIB / "v0020")
    sc = _scene(-W, 0.0, 0.0, 1.0)
    ex = Execution(lib["lane_bypass"], sc.reframe(-W, 0.0, 0.0, speed_mps=0.0), {"side": "left"},
                   ranges=dict(lib.range_of("lane_bypass")))
    t = next(s.t for s in ex.plan.samples if s.speed < -0.5)
    monkeypatch.delenv("RELAY_SIGNED_SPEED", raising=False)
    assert _signed(sc, ex.plan, t).ego.speed_mps == 1.0
    monkeypatch.setenv("RELAY_SIGNED_SPEED", "1")
    assert _signed(sc, ex.plan, t).ego.speed_mps == -1.0
    assert _signed(sc, ex.plan, ex.plan.samples[-1].t).ego.speed_mps == 1.0    # held at rest
