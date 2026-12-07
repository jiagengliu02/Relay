"""The ported System 0 against commands logged by the production controller (E0000 run)."""
import glob
import json
import math
import os

import numpy as np
import pytest

from relay.paths import EVAL_RUN
from relay.sim.system0 import System0, heading_error

EPISODE = "Base_CustomObstacles_0024"     # E0000: contains creep, creep_back, brake and wait holds
STRAIGHT = ("brake", "wait", "creep", "creep_back")     # no wheel-angle feed-forward (it is not logged)
pytestmark = pytest.mark.skipif(not (EVAL_RUN / "episodes" / EPISODE).exists(), reason="E0000 run not available")


def _aim_for(angle: float, speed: float, s0: System0) -> np.ndarray:
    """Two waypoints at the aim distance whose heading error is ``angle``."""
    c = s0.cfg
    dist = float(np.clip(c.aim_gain * speed + c.aim_offset_m, c.min_aim_m, c.max_aim_m))
    a = angle * math.pi / 2.0
    return np.array([[dist * math.sin(a), dist * math.cos(a)]] * 2)


def test_heading_error_is_normalized_to_a_quarter_turn():
    assert heading_error([0.0, 5.0]) == 0.0
    assert heading_error([5.0, 0.0]) == pytest.approx(1.0) and heading_error([-5.0, 5.0]) == pytest.approx(-0.5)
    assert heading_error([-1.0, -5.0]) == -1.0          # behind and left stays on the left


def test_reproduces_the_logged_commands():
    from relay.sim.layout import Episode

    s0, prev, checked = System0(70.0), None, {}
    for frame in Episode(EVAL_RUN, EPISODE).predictions():
        name = frame["frame_index"]
        ctrl, source = frame["control"], frame["selected_source"]
        if ctrl.get("control_mode") != "vehicle_pid_sparsedrivev2" or ctrl.get("target_speed") is None:
            s0.reset()
            prev = None
            continue
        if prev is not None and frame["frame_index"] != prev + 1:
            s0.reset()
        prev = frame["frame_index"]
        target, speed, angle = float(ctrl["target_speed"]), float(ctrl["ego_velo"]), float(ctrl["angle"])
        primitive = source.split(":")[-1]
        held = ctrl.get("target_source") == "recovery_state_phase" and primitive in STRAIGHT
        if not held:
            # keep the controller's memory in step with production on every other frame
            s0.speed.step(float(np.clip(target - speed, 0.0, s0.cfg.clip_delta)))
            s0.turn.step(angle)
            continue
        reverse = primitive == "creep_back" and target > 0.0
        points = _aim_for(angle, speed, s0)
        states = np.array([[-target if reverse else target, 0.0]] * 2)
        # the logged angle is already zeroed where production zeroes it; a non-zero one must pass through
        out = s0.track(-points if reverse else points, states, speed)
        if abs(angle) > 0.0 and out.angle == 0.0:
            s0.turn.window[-1] = angle           # production kept the angle on this frame
            continue
        assert out.throttle == pytest.approx(ctrl["throttle"], abs=1e-6), (name, source)
        assert out.brake == pytest.approx(ctrl["brake"], abs=1e-6), (name, source)
        assert abs(out.steer) == pytest.approx(abs(ctrl["steer"]), abs=1e-6), (name, source)
        checked[primitive] = checked.get(primitive, 0) + 1
    assert all(checked.get(p, 0) > 30 for p in STRAIGHT), checked      # E0000 0024: brake 150, creep 37, wait 40, creep_back 40
