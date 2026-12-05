"""Closed-loop run of a primitive with ideal tracking.

The vehicle follows each plan exactly, so this isolates the graph logic: which
guards fire on the live scene and how the plan changes.  The proxy environment
replaces the ideal tracking with System 0 and the calibrated vehicle model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, List, Mapping, Optional

from relay.library.spec import Primitive
from relay.library.execute import Execution, Transition
from relay.library.rollout import FINE_DT
from relay.library.scene import Scene

WorldFn = Callable[[float], Scene]   # time -> scene in the world frame (ego fields ignored)


@dataclass
class SimStep:
    t: float
    x: float
    y: float
    heading: float
    speed: float
    step: Optional[str]


@dataclass
class SimResult:
    status: str
    reason: str
    trace: List[SimStep]
    transitions: List[Transition]
    replans: int


def _compose(frame, x: float, y: float, heading: float):
    """Pose given in ``frame`` (x, y, heading of that frame in the world) -> world pose."""
    fx, fy, fh = frame
    wx = fx + x * math.cos(fh) + y * math.sin(fh)
    wy = fy - x * math.sin(fh) + y * math.cos(fh)
    return wx, wy, fh + heading


def simulate(primitive: Primitive, world: WorldFn, values: Optional[Mapping[str, Any]] = None, *,
             ranges: Optional[Mapping[str, Any]] = None, params: Optional[Mapping[str, Any]] = None,
             speed: float = 0.0, max_sec: float = 60.0) -> SimResult:
    pose = (0.0, 0.0, 0.0)            # world pose of the ego (the world frame is the initial ego frame)
    live = world(0.0).reframe(*pose, speed_mps=speed)
    ex = Execution(primitive, live, values, ranges=ranges, params=params)
    frame = pose                       # world pose of the frame the current plan is expressed in
    trace = [SimStep(0.0, *pose, speed, ex.step)]
    replans = 0
    while not ex.done and ex.t < max_sec:
        t_next = ex.t + FINE_DT
        # ideal tracking: the ego is where the current plan says it is at t_next
        smp = next((s for s in ex.plan.samples if s.t >= t_next - 1e-9), ex.plan.samples[-1])
        pose = _compose(frame, smp.x, smp.y, smp.heading)
        speed = smp.speed
        live = world(t_next).reframe(*pose, speed_mps=speed)
        ex.tick(live)
        if ex.replanned:
            frame, replans = pose, replans + 1
        trace.append(SimStep(ex.t, *pose, speed, ex.step))
    status = ex.status if ex.done else "timeout"
    return SimResult(status, ex.plan.reason, trace, ex.history, replans)
