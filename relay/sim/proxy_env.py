"""Proxy rollout of one primitive invocation: plan, System 0, calibrated vehicle.

Each 0.05 s tick repeats what happens on the vehicle while a primitive is held:

1. the plan rows still ahead are expressed in the current ego frame;
2. System 0 (:mod:`relay.sim.system0`) turns them into throttle, brake and steer;
3. the calibrated vehicle (:mod:`relay.sim.vehicle`) responds;
4. the primitive's graph is stepped on the live scene, which may cut the
   running step short or change the path through the graph (a new plan).

The rollout ends when the primitive exits or aborts, when the ego box touches
an object, or when the ego leaves the lanes of the scene.  Only contacts the ego is at fault for end a rollout (the rule nuPlan scores
with): the logged traffic is replayed and does not react, so a vehicle that
followed the logged ego drives into an ego that stops earlier.  A contact with
a moving agent while the ego is (nearly) stopped inside its route lane, or one that
comes from behind while the ego is not reversing, is recorded in ``not_at_fault``
and the rollout goes on.  A stopped ego that sticks out of its lane and is hit from
the front is at fault: it stands in that agent's way.  Scripted (synthetic) scenes switch this off with
``at_fault_only=False``: there the agents' motion is the test's specification,
not a replay of a different ego.  An object the ego
box already overlaps at the start (a recovery chosen after a bump, or a
detection box that is too large) is reported as ``start_contact`` and only
counts as a collision once the ego has come clear of it and touches it again.

The world is a function ``t -> Scene`` in a fixed frame whose origin is the ego
pose at the start (x right, y forward).  It is what the vehicle perceives and
what the primitive's guards read; ``truth``, when given, is what the ego can
actually touch (an object perception has not found yet is only there).  ``relay.library.closed_loop`` runs the
same loop with ideal tracking, which isolates the graph logic; the difference
between the two is what System 0 and the vehicle add.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from relay.library.execute import Execution, Plan, Transition
from relay.library.geometry import box_corners, boxes_overlap
from relay.library.rollout import FINE_DT, ROW_DT
from relay.library.scene import Scene, _to_frame
from relay.library.spec import Primitive
from relay.sim.system0 import Control, System0
from relay.sim.vehicle import Vehicle, VehicleState

WorldFn = Callable[[float], Scene]

HORIZON_ROWS = 6                 # plan rows System 0 is shown (3 s), as in the harness
OFF_ROAD_TICKS = 2               # consecutive ticks off the lanes before the rollout ends
OFF_ROAD_MARGIN_M = 0.3          # how far past a lane edge the ego centre may be
OUTCOMES = ("success", "stall", "collision", "off_road")
STOPPED_MPS = 0.3                # an ego slower than this is not at fault for a moving agent's contact
MOVING_MPS = 0.5                 # an agent faster than this is moving


@dataclass(frozen=True)
class Tick:
    t: float
    x: float                     # driven pose, world frame
    y: float
    heading: float
    speed: float                 # signed
    step: Optional[str]
    throttle: float
    brake: float
    steer: float
    reverse: bool
    plan_x: float                # where the plan puts the ego at this time
    plan_y: float
    plan_heading: float
    plan_speed: float


@dataclass
class Episode:
    outcome: str                 # success | stall | collision | off_road
    status: str                  # how the primitive ended: exit | abort | not_applicable | timeout | cut
    reason: str
    ticks: List[Tick]
    transitions: List[Transition]
    replans: int
    hit: Optional[str] = None    # id of the object that was touched
    start_contact: Tuple[str, ...] = ()   # objects the ego box already overlapped at the start
    args: Dict[str, Any] = field(default_factory=dict)
    onboard: Dict[str, Any] = field(default_factory=dict)   # what the onboard verifier said (runner)
    not_at_fault: Tuple[str, ...] = ()    # moving agents that touched a stopped ego or hit it from behind

    @property
    def duration(self) -> float:
        return self.ticks[-1].t if self.ticks else 0.0

    def tracking_error(self) -> Dict[str, float]:
        """Largest gaps between driven and planned motion (m, m, deg)."""
        along = across = heading = 0.0
        for k in self.ticks:
            fwd = (math.sin(k.plan_heading), math.cos(k.plan_heading))
            dx, dy = k.x - k.plan_x, k.y - k.plan_y
            along = max(along, abs(dx * fwd[0] + dy * fwd[1]))
            across = max(across, abs(dx * fwd[1] - dy * fwd[0]))
            dh = (k.heading - k.plan_heading + math.pi) % (2.0 * math.pi) - math.pi
            heading = max(heading, abs(math.degrees(dh)))
        return {"along_m": along, "across_m": across, "heading_deg": heading}


def _to_world(frame: Tuple[float, float, float], x, y, heading=0.0):
    fx, fy, fh = frame
    return (fx + x * math.cos(fh) + y * math.sin(fh), fy - x * math.sin(fh) + y * math.cos(fh), fh + heading)


class _Tracked:
    """A plan with its rows in the world frame."""

    def __init__(self, plan: Plan, frame: Tuple[float, float, float]) -> None:
        self.plan, self.frame = plan, frame
        rows = plan.rows()
        self.n = len(rows["t"])
        if self.n:
            wx, wy, _ = _to_world(frame, rows["xy"][:, 0], rows["xy"][:, 1])
            self.xy = np.stack([wx, wy], axis=1)
            self.states = np.stack([rows["speed"], rows["steer"]], axis=1)

    def ahead(self, t: float, pose: Tuple[float, float, float]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Rows from the current one on, in the ego frame at ``pose``, padded to the horizon."""
        if not self.n:
            return None
        prog = min(self.n - 1, int(math.floor(max(t - self.plan.t0, 0.0) / ROW_DT + 1e-9)))
        idx = np.minimum(np.arange(prog, prog + HORIZON_ROWS), self.n - 1)
        return _to_frame(self.xy[idx], *pose), self.states[idx]

    def planned(self, t: float) -> Tuple[float, float, float, float]:
        samples = self.plan.samples
        if not samples:
            return (*self.frame, 0.0)
        k = min(len(samples) - 1, max(0, int(round((t - self.plan.t0) / FINE_DT)) - 1))
        s = samples[k]
        return (*_to_world(self.frame, s.x, s.y, s.heading), s.speed)


def _pose(state: VehicleState) -> Tuple[float, float, float]:
    # the vehicle integrates (forward, right, yaw); the scene frame is (right, forward, heading)
    return float(state.y[0]), float(state.x[0]), float(state.yaw[0])


def _touching(scene: Scene, pose: Tuple[float, float, float]) -> List[str]:
    lim = scene.ego.limits
    ego = box_corners(*pose, lim.length_m, lim.width_m)
    reach = 0.5 * math.hypot(lim.length_m, lim.width_m)
    out = []
    for obj in scene.objects:
        if math.hypot(obj.x - pose[0], obj.y - pose[1]) > reach + 0.5 * math.hypot(obj.length_m, obj.width_m):
            continue
        if boxes_overlap(ego, obj.corners()):
            out.append(obj.id)
    return out


OUT_OF_LANE_M = 0.1        # how far the stopped ego's side may stick out of its lane and still be not at fault


def _at_fault(scene: Scene, pose: Tuple[float, float, float], v: float, oid: str) -> bool:
    """Whether the ego is at fault for touching ``oid`` (nuPlan's rule: not when stopped, not when rear-ended)."""
    obj = next((o for o in scene.objects if o.id == oid), None)
    if obj is None or obj.kind == "static" or obj.speed < MOVING_MPS:
        return True
    along = (obj.x - pose[0]) * math.sin(pose[2]) + (obj.y - pose[1]) * math.cos(pose[2])
    if abs(v) < STOPPED_MPS:
        # a stopped ego is not at fault -- unless it stands out of its route lane and the agent
        # comes at it from the front: then it is parked in that agent's way (CARLA's traffic
        # drives into it, and the leaderboard counts the collision)
        lane = scene.route_lane
        if lane is None or along <= 0.0:
            return False
        _, d = lane.center.project(np.array(pose[:2]))
        return abs(d) + 0.5 * scene.ego.limits.width_m > 0.5 * lane.width_m + OUT_OF_LANE_M
    behind = along < -0.25 * scene.ego.limits.length_m
    return not (behind and v >= 0.0)


def _on_lanes(scene: Scene, pose: Tuple[float, float, float]) -> bool:
    lanes = [lane for lane in (scene.route_lane, scene.left, scene.right) if lane is not None and lane.drivable]
    return any(lane.contains(pose[:2], OFF_ROAD_MARGIN_M) for lane in lanes)


def run(primitive: Primitive, world: WorldFn, values: Optional[Mapping[str, Any]] = None, *,
        vehicle: Vehicle, truth: Optional[WorldFn] = None, system0: Optional[System0] = None,
        ranges: Optional[Mapping[str, Any]] = None, params: Optional[Mapping[str, Any]] = None,
        speed: float = 0.0, start: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        max_sec: float = 60.0, at_fault_only: bool = True) -> Episode:
    """Run ``primitive`` at ``speed`` until it ends.

    The ego starts at the origin of ``world`` unless ``start`` gives another
    pose ``(x right, y forward, heading)`` in that frame.
    """
    system0 = system0 or System0(vehicle.p.max_steer_deg)
    system0.reset()
    truth = truth or world
    state = VehicleState.at(x=start[1], y=start[0], yaw=start[2], v=speed,
                            brake=1.0 if abs(speed) < 0.05 else 0.0)
    pose = _pose(state)
    start_contact = tuple(_touching(truth(0.0), pose))
    exempt = set(start_contact)
    feedback_override = primitive.name == "back_bypass"      # as in the production controller
    ex = Execution(primitive, world(0.0).reframe(*pose, speed_mps=speed), values, ranges=ranges, params=params)
    tracked = _Tracked(ex.plan, pose)
    ticks: List[Tick] = []
    replans, off_road, hit, cut = 0, 0, None, ""
    not_at_fault: List[str] = []

    while not ex.done and ex.t < max_sec:
        ahead = tracked.ahead(ex.t, pose)
        v = float(state.v[0])
        ctrl = Control(0.0, 1.0, 0.0, False) if ahead is None else system0.track(
            *ahead, v, feedback_override=feedback_override)
        state = vehicle.step(state, ctrl.throttle, ctrl.brake, ctrl.steer, ctrl.reverse)
        pose, v = _pose(state), float(state.v[0])
        now = world(ex.t + FINE_DT)
        ex.tick(now.reframe(*pose, speed_mps=v))
        ticks.append(Tick(ex.t, *pose, v, ex.step, ctrl.throttle, ctrl.brake, ctrl.steer, ctrl.reverse,
                          *tracked.planned(ex.t)))
        if ex.replanned:
            tracked, replans = _Tracked(ex.plan, pose), replans + 1

        real = now if truth is world else truth(ex.t)
        touching = _touching(real, pose)
        exempt &= set(touching)                      # clear of it once: from now on it counts
        hit = None
        for o in touching:
            if o in exempt:
                continue
            if not at_fault_only or _at_fault(real, pose, v, o):
                hit = o
                break
            if o not in not_at_fault:
                not_at_fault.append(o)
        off_road = 0 if _on_lanes(real, pose) else off_road + 1
        if hit is not None:
            cut = f"touched {hit}"
            break
        if off_road >= OFF_ROAD_TICKS:
            cut = "left the lanes"
            break

    if cut:
        outcome, status, reason = ("collision" if hit else "off_road"), "cut", cut
    else:
        status = ex.status if ex.done else "timeout"
        reason = ex.plan.reason
        outcome = "success" if status == "exit" else "stall"
    return Episode(outcome, status, reason, ticks, ex.history, replans, hit, start_contact, vars(ex.a).copy(),
                   not_at_fault=tuple(not_at_fault))
