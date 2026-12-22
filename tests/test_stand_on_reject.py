"""RELAY_STAND_ON_REJECT: a refused replan while the car is out of its lane stands instead of ending the hold."""
import numpy as np
import pytest

from relay.library import Ego, Limits, Obj, Scene, straight_lane, unroll
from relay.library import bridge as B
from relay.paths import ARTIFACTS
from relay.library.store import load_library

LIB_DIR = ARTIFACTS / "runs" / "standoff" / "library" / "v0023"
pytestmark = pytest.mark.skipif(not LIB_DIR.exists(), reason="standoff library not present")


def _scene(off):
    return Scene(ego=Ego(0.0, Limits()), route_lane=straight_lane(off, 3.5),
                 left=straight_lane(off - 3.5, 3.5, flow="opposing"),
                 objects=(Obj("box", "static", off, 8.0, length_m=3.0, width_m=1.8),))


class _Orch:
    def __init__(self, verifier):
        self.verifier = verifier
        self.verifier_threshold = 0.43
        self._recovery_hold = None

    @staticmethod
    def _info_to_pose(info):
        return info["pose"]

    @staticmethod
    def _local_plan_to_world(plan, pose):
        return np.asarray(plan, dtype=np.float64) + np.asarray(pose[:2])


class _Verifier:
    def __init__(self):
        self.accept = False

    def score(self, traj, info):
        return 0.6 if self.accept else 0.0


class _Prim:
    name = "lane_bypass"

    @staticmethod
    def out(step):
        return []                                  # no "always" self-loop: a refusal would end the hold


class _Ex:
    """Replans (to a moving plan) on every tick; reroll makes the same plan."""

    def __init__(self, plan):
        self.plan = plan
        self.t = 0.0
        self.replanned = False
        self.primitive = _Prim()
        self.rerolls = 0

    def tick(self, scene, dt):
        self.t += dt
        self.replanned = True
        return self.plan

    def _replan(self, scene, after, take):
        pass

    def reroll(self, scene):
        self.rerolls += 1
        return True


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(B, "scene_from_info", lambda info, privileged_info=None, limits=None: info["scene"])
    lib = load_library(LIB_DIR)
    plan = unroll(lib["lane_bypass"], _scene(0.0), dict(side="left"), ranges=dict(lib.range_of("lane_bypass")))
    assert plan.ok and plan.samples
    ver = _Verifier()
    orch = _Orch(ver)
    ex = _Ex(plan)
    orch._recovery_hold = {"name": "lane_bypass_left", "output_num_poses": 6, "plan_dt_sec": 0.5,
                           "start_ts": 0.0, "execute_seconds": 10.0, "prog": 0,
                           "_relay_cl": {"ex": ex, "last_ts": 0.0}}
    return B.Bridge(lib), orch, ex, ver


def _tick(bridge, orch, t, off):
    bridge.hold_tick(orch, {"timestamp": t, "pose": (5.0, 7.0, 0.0), "scene": _scene(off)}, None)


def test_out_of_lane():
    assert not B._out_of_lane(_scene(0.0))
    assert B._out_of_lane(_scene(1.5))


def test_default_off_ends_the_hold(setup, monkeypatch):
    monkeypatch.delenv("RELAY_STAND_ON_REJECT", raising=False)
    bridge, orch, ex, ver = setup
    _tick(bridge, orch, 0.05, 1.5)
    assert orch._recovery_hold["execute_seconds"] == 0.0


def test_in_lane_still_ends_the_hold(setup, monkeypatch):
    monkeypatch.setenv("RELAY_STAND_ON_REJECT", "1")
    bridge, orch, ex, ver = setup
    _tick(bridge, orch, 0.05, 0.0)
    assert orch._recovery_hold["execute_seconds"] == 0.0


def test_out_of_lane_stands_then_resumes(setup, monkeypatch):
    monkeypatch.setenv("RELAY_STAND_ON_REJECT", "1")
    bridge, orch, ex, ver = setup
    hold = orch._recovery_hold
    _tick(bridge, orch, 0.05, 1.5)
    assert hold["execute_seconds"] == 1.0 and "stand_ts" in hold["_relay_cl"]
    assert np.allclose(hold["world_plan"], [5.0, 7.0]) and not np.any(hold["states"])
    t = 0.05
    for _ in range(40):                                # 2 s of refusals: still standing, rerolled every 0.5 s
        t = round(t + 0.05, 2)
        _tick(bridge, orch, t, 1.5)
    assert hold["execute_seconds"] == 1.0 and 3 <= ex.rerolls <= 5
    ver.accept = True
    for _ in range(12):
        t = round(t + 0.05, 2)
        _tick(bridge, orch, t, 1.5)
    assert "stand_ts" not in hold["_relay_cl"]
    assert hold["execute_seconds"] > 1.0 and np.any(hold["states"][:, 0])


def test_stand_gives_up_after_the_limit(setup, monkeypatch):
    monkeypatch.setenv("RELAY_STAND_ON_REJECT", "1")
    bridge, orch, ex, ver = setup
    t = 0.05
    _tick(bridge, orch, t, 1.5)
    while t < B.STAND_ON_REJECT_MAX_S + 0.5:
        t = round(t + 0.05, 2)
        _tick(bridge, orch, t, 1.5)
    assert orch._recovery_hold["execute_seconds"] == 0.0
