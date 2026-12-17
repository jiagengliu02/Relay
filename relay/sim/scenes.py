"""Rebuild the scene of a logged failure for proxy rollouts.

Two sources are combined:

* lanes come from the town's OpenDRIVE map, loaded offline through the CARLA
  Python module (no simulator needed): the lane the ego is in, followed ahead
  and behind, and the lane on either side with its traffic direction;
* objects come from the perception telemetry of the logged run (5 Hz): what the
  vehicle detected, with tracked velocity.

What this is not: ground truth.  The E_0 run recorded no simulator state, so
an object the perception missed is missing here too, roadside geometry (fences,
kerbs) is absent, and the logged traffic does not react to a different ego
motion.  A candidate that looks good here still has to pass paired rehearsal
in CARLA.

Scenes are returned in the ego frame of the chosen frame (x right, y forward),
which is also the world frame of :func:`relay.sim.proxy_env.run`.
"""
from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from relay.library.geometry import Polyline
from relay.library.scene import Ego, Lane, Limits, Obj, Scene
from relay.paths import CARLA_ROOT, E0_RUN
from relay.sim.trace import _scenario_dir, world_to_local

TELEMETRY_HZ = 5.0
FRAME_DT = 0.05
KINDS = {"vehicle": "vehicle", "pedestrian": "pedestrian"}


# --------------------------------------------------------------------------- map
class TownMap:
    def __init__(self, town: str = "Town13") -> None:
        import carla                                   # only the map parser is used
        self._carla = carla
        xodr = (CARLA_ROOT / "CarlaUE4/Content/Carla/Maps" / town / "OpenDrive" / f"{town}.xodr").read_text()
        self.map = carla.Map(town, xodr)

    def lanes(self, pose: Sequence[float], z: float = 0.0, *, ahead_m: float = 120.0,
              behind_m: float = 30.0, step_m: float = 1.0) -> Dict[str, Optional[Lane]]:
        """``route``, ``left`` and ``right`` lanes around a world pose ``(x, y, yaw)``, in its ego frame."""
        carla = self._carla
        x, y, yaw = (float(v) for v in pose)
        start = self.map.get_waypoint(carla.Location(x=x, y=y, z=float(z)), project_to_road=True,
                                      lane_type=carla.LaneType.Driving)
        if start is None:
            return {"route": None, "left": None, "right": None}
        aligned = math.cos(math.radians(start.transform.rotation.yaw) - yaw) >= 0.0
        if not aligned:
            # The ego stands (partly) in an opposing lane, e.g. half-way through a bypass: its route
            # lane is the nearest lane that runs its way, not the one under its reference point.
            here = carla.Location(x=x, y=y, z=float(z))
            same = [wp for wp in (start.get_left_lane(), start.get_right_lane())
                    if wp is not None and wp.lane_type == carla.LaneType.Driving
                    and math.cos(math.radians(wp.transform.rotation.yaw) - yaw) >= 0.0]
            if same:
                start = min(same, key=lambda wp: wp.transform.location.distance(here))
                aligned = True

        def walk(forward: bool, length: float) -> list:
            out, wp = [], start
            along_lane = forward == aligned            # step with or against the lane's own direction
            for _ in range(int(length / step_m)):
                options = wp.next(step_m) if along_lane else wp.previous(step_m)
                if not options:
                    break
                # without the route, keep to the straightest continuation at a fork
                wp = min(options, key=lambda o: abs(_wrap_deg(o.transform.rotation.yaw - wp.transform.rotation.yaw)))
                out.append(wp)
            return out

        chain = list(reversed(walk(False, behind_m))) + [start] + walk(True, ahead_m)
        here = next(i for i, wp in enumerate(chain) if wp is start)

        def to_lane(points: List[Tuple[float, float]], width: float, flow: str, drivable: bool) -> Optional[Lane]:
            if len(points) < 2:
                return None
            return Lane(center=Polyline(world_to_local(np.array(points), (x, y, yaw))),
                        width_m=float(width), flow=flow, drivable=drivable)

        route = to_lane([(wp.transform.location.x, wp.transform.location.y) for wp in chain],
                        start.lane_width, "same", True)

        def beside(left_of_ego: bool) -> Optional[Lane]:
            pick = (lambda wp: wp.get_left_lane()) if left_of_ego == aligned else (lambda wp: wp.get_right_lane())
            first = pick(start)
            if first is None or first.lane_type in (carla.LaneType.NONE, carla.LaneType.Sidewalk,
                                                    carla.LaneType.Median, carla.LaneType.Border):
                return None
            # the stretch around the ego over which the neighbour keeps its type
            pts: Dict[int, Tuple[float, float]] = {}
            for direction in (range(here, len(chain)), range(here - 1, -1, -1)):
                for i in direction:
                    nb = pick(chain[i])
                    if nb is None or nb.lane_type != first.lane_type:
                        break
                    pts[i] = (nb.transform.location.x, nb.transform.location.y)
            same = math.cos(math.radians(first.transform.rotation.yaw) - yaw) >= 0.0
            return to_lane([pts[i] for i in sorted(pts)], first.lane_width, "same" if same else "opposing",
                           first.lane_type == carla.LaneType.Driving)

        return {"route": route, "left": beside(True), "right": beside(False)}


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


@lru_cache(maxsize=2)
def town_map(town: str = "Town13") -> TownMap:
    return TownMap(town)


# --------------------------------------------------------------------------- telemetry
@dataclass(frozen=True)
class Detections:
    frame: int
    pose: Tuple[float, float, float]        # ego world x, y, yaw at this record
    z: float
    agents: Tuple[dict, ...]


@lru_cache(maxsize=8)
def telemetry(episode: str, run: Path = E0_RUN) -> Tuple[Detections, ...]:
    out = []
    with open(_scenario_dir(Path(run) / "episodes" / episode) / "perception_telemetry.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            try:
                pos, rot = r["ego_pos"], r["ego_rot"]
                out.append(Detections(int(r["consumed_frame_index"]),
                                      (float(pos[0]), float(pos[1]), float(rot[2])), float(pos[2]),
                                      tuple(r.get("final_agents") or ())))
            except (KeyError, TypeError, ValueError, IndexError):
                continue
    return tuple(sorted(out, key=lambda d: d.frame))


def _objects(det: Detections, origin: Sequence[float], dt: float = 0.0) -> Tuple[Obj, ...]:
    """Detected agents of one record in the frame of ``origin``, moved ``dt`` s along their velocity."""
    ox, oy, oyaw = origin
    out = []
    for a in det.agents:
        try:
            wx, wy = float(a["agent_pos_world"][0]), float(a["agent_pos_world"][1])
            vel = a.get("agent_vel_vec") or (0.0, 0.0)
            vx, vy = float(vel[0]), float(vel[1])
            length, width = float(a["agent_extent"][0]), float(a["agent_extent"][1])
            heading = float(a["agent_heading"])
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        (lx, ly), = world_to_local(np.array([[wx + vx * dt, wy + vy * dt]]), origin)
        (lvx, lvy), = world_to_local(np.array([[vx, vy]]), (0.0, 0.0, oyaw))
        out.append(Obj(id=str(a.get("agent_id", len(out))), kind=KINDS.get(str(a.get("object_type")), "static"),
                       x=float(lx), y=float(ly), heading=heading - oyaw, length_m=length, width_m=width,
                       vx=float(lvx), vy=float(lvy)))
    return tuple(out)


def logged_speed(episode: str, frame: int, run: Path = E0_RUN) -> float:
    """Ego speed (m/s, unsigned) logged at ``frame``."""
    file = _scenario_dir(Path(run) / "episodes" / episode) / "predictions" / f"{int(frame):05d}.json"
    return float(json.loads(file.read_text())["control"]["ego_velo"])


# --------------------------------------------------------------------------- scenes
ARRIVAL_MIN_SPEED_MPS = 3.0      # a track first seen after the commit counts as traffic arriving
ARRIVAL_MIN_RANGE_M = 30.0       # ... only if it shows up this far from the logged ego, moving this fast
MOVING_MPS = 0.5
SAME_PROP_M = 1.0                # a "new" static detection this close to a known one is the same object
SAME_CAR_M = 6.0


def _record_at(dets: Sequence[Detections], frame: float) -> Detections:
    i = bisect.bisect_right([d.frame for d in dets], frame) - 1
    return dets[max(i, 0)]


@dataclass(frozen=True)
class _Track:
    obj: Obj                         # state at ``t_ref`` in the origin frame
    t_ref: float
    seen_from: float                 # time from which the vehicle perceives it

    def at(self, t: float) -> Obj:
        return self.obj.at(t - self.t_ref)


@dataclass
class LoggedWorld:
    """World of a logged failure from its commit frame on.

    ``perceived(t)`` is what the vehicle sees and drives the primitive's guards;
    ``truth(t)`` is what it can hit.  The two differ only in *when* an object
    shows up: static objects found later in the log are there from the start
    in ``truth`` and enter ``perceived`` when the logged vehicle first saw them.
    """

    episode: str
    frame: int
    base: Scene
    tracks: Tuple[_Track, ...]
    origin: Tuple[float, float, float]      # world pose of the frame (CARLA x, y, yaw)

    def perceived(self, t: float) -> Scene:
        return replace(self.base, t=float(t),
                       objects=tuple(k.at(t) for k in self.tracks if t >= k.seen_from - 1e-9))

    def truth(self, t: float) -> Scene:
        return replace(self.base, t=float(t), objects=tuple(k.at(t) for k in self.tracks))

    __call__ = perceived


def logged_scene(episode: str, frame: int, **kwargs) -> Scene:
    """The scene the vehicle had at ``frame`` of a logged episode, in its own ego frame."""
    return logged_world(episode, frame, **kwargs).perceived(0.0)


def logged_world(episode: str, frame: int, *, speed: Optional[float] = None, limits: Optional[Limits] = None,
                 horizon_s: float = 40.0, run: Path = E0_RUN, town: str = "Town13") -> LoggedWorld:
    """Rebuild the world around ``frame`` in the ego frame the vehicle had at that frame.

    Replaying the detections logged after the commit as they are would replay
    the consequences of the logged maneuver: oncoming cars that stopped because
    the logged ego blocked their lane would block every candidate too.  So the
    log after the commit is used only for what does not depend on the ego:

    * objects detected at the commit keep their velocity (static ones stay);
    * a static object first detected later is added (it was there all along);
    * a vehicle or pedestrian first detected later is added as arriving traffic
      if it appears far away and moving, and then keeps its velocity.  A track
      that shows up close or slow is taken to be a re-detection of traffic the
      logged ego had already disturbed, and is dropped.
    """
    dets = telemetry(episode, Path(run))
    first = _record_at(dets, frame)
    origin, z = first.pose, first.z
    lanes = town_map(town).lanes(origin, z)
    if lanes["route"] is None:
        raise ValueError(f"{episode}@{frame}: no driving lane under the ego")
    if speed is None:
        speed = logged_speed(episode, frame, Path(run))
    base = Scene(ego=Ego(speed, limits or Limits()), route_lane=lanes["route"], left=lanes["left"],
                 right=lanes["right"])

    def still(o: Obj) -> Obj:
        return replace(o, vx=0.0, vy=0.0) if o.speed < MOVING_MPS else o

    t0 = (first.frame - frame) * FRAME_DT
    tracks: List[_Track] = [_Track(still(o), t0, -math.inf) for o in _objects(first, origin)]
    known = {k.obj.id for k in tracks}
    for det in dets:
        t = (det.frame - frame) * FRAME_DT
        if det.frame <= first.frame or t > horizon_s:
            continue
        for obj in _objects(det, origin):
            if obj.id in known:
                continue
            known.add(obj.id)
            if obj.kind == "static":
                if any(k.obj.static and math.hypot(k.obj.x - obj.x, k.obj.y - obj.y) < SAME_PROP_M for k in tracks):
                    continue
                tracks.append(_Track(replace(obj, vx=0.0, vy=0.0), t, t))
                continue
            (ex, ey), = world_to_local(np.array([det.pose[:2]]), origin)
            far = math.hypot(obj.x - ex, obj.y - ey) >= ARRIVAL_MIN_RANGE_M
            if not (far and obj.speed >= ARRIVAL_MIN_SPEED_MPS):
                continue
            if any(not k.obj.static and math.hypot(k.at(t).x - obj.x, k.at(t).y - obj.y) < SAME_CAR_M for k in tracks):
                continue
            tracks.append(_Track(obj, t, t))
    return LoggedWorld(episode, int(frame), base, tuple(tracks), origin)
