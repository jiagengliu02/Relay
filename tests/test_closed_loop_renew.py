"""RELAY_CLOSED_LOOP_RENEW_S: closed-loop lane_bypass keeps waiting past hold_max_s instead of handing back.

Oncoming traffic every 5 s never leaves a gap long enough to pass; without renewal the primitive
exits after hold_max_s (30 s) and System 0 takes over.
"""
import math

import numpy as np
import pytest

from relay.paths import ARTIFACTS
from relay.library import Ego, Limits, Obj, Scene, load_library, straight_lane

LIB_DIR = ARTIFACTS / "runs" / "standoff" / "library" / "v0015"
pytestmark = pytest.mark.skipif(not LIB_DIR.exists(), reason="v0015 not present")
L = Limits()
W = 3.5


def _world(t):
    objs = [Obj("trailer", "static", 0.0, 8.0, length_m=3.0, width_m=1.8)]
    objs += [Obj(f"cone{i}", "static", 0.3, 11.0 + 2 * i, length_m=0.4, width_m=0.4) for i in range(6)]
    for k in range(-2, 6):                                     # a car every 5 s at 14 m/s
        y = 60.0 + 70.0 * k - 14.0 * (t % 5.0)
        if -30.0 < y < 60.0:
            objs.append(Obj(f"car{k}", "vehicle", -W, y, heading=math.pi, length_m=4.5, width_m=1.9, vy=-14.0))
    return Scene(ego=Ego(0.0, L), route_lane=straight_lane(0.0, W),
                 left=straight_lane(-W, W, flow="opposing"), objects=tuple(objs))


class _Orch:
    def __init__(self):
        self.verifier = None
        self.verifier_threshold = 0.43
        self._recovery_hold = None

    @staticmethod
    def _info_to_pose(info):
        return info["pose"]

    @staticmethod
    def _local_plan_to_world(plan, pose):
        return np.c_[np.asarray(plan, dtype=np.float64), np.zeros(len(plan))]


def _run(monkeypatch, renew, until):
    from relay.library import bridge as B
    monkeypatch.setattr(B, "scene_from_info", lambda info, privileged_info=None, limits=None: info["scene"])
    monkeypatch.setattr(B, "CLOSED_LOOP_PRIMITIVES", ("lane_bypass", "back_bypass"))
    monkeypatch.setenv("RELAY_CLOSED_LOOP_RENEW_S", str(renew))
    bridge = B.Bridge(load_library(LIB_DIR))
    orch = _Orch()
    info = {"timestamp": 0.0, "pose": (0.0, 0.0, 0.0), "scene": _world(0.0)}
    traj, states = bridge._plan("lane_bypass_left", {}, info, None, 6)
    orch._recovery_hold = {"name": "lane_bypass_left", "states": states, "output_num_poses": 6,
                           "plan_dt_sec": 0.5, "start_ts": 0.0, "execute_seconds": 4.0, "prog": 0}
    bridge.hold_tick(orch, info, None)
    cl = orch._recovery_hold.get("_relay_cl")
    assert cl is not None
    t, renewals, entered = 0.0, 0, False
    while t < until:
        t = round(t + 0.05, 2)
        before = cl["ex"]
        bridge.hold_tick(orch, {"timestamp": t, "pose": (0.0, 0.0, 0.0), "scene": _world(t)}, None)
        renewals += cl["ex"] is not before
        entered |= any(tr.dst == "enter" for tr in cl["ex"].plan.transitions if tr.t <= cl["ex"].t)
        if cl["ex"].done:
            break
    return t, renewals, cl["ex"], entered


def test_without_renewal_the_wait_runs_out(monkeypatch):
    t, renewals, ex, entered = _run(monkeypatch, 0, 60.0)
    assert renewals == 0 and ex.done and t < 40.0 and not entered


def test_renewal_keeps_waiting_until_the_cap(monkeypatch):
    t, renewals, ex, entered = _run(monkeypatch, 75, 70.0)
    assert renewals >= 1 and not ex.done and not entered
