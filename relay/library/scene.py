"""What a primitive may read at inference time: the onboard scene.

Everything is expressed in the ego-local frame of the moment the scene was
built (x = right, y = forward, ego rear-axle reference at the origin).  The
scene holds only quantities the vehicle has onboard: its own state, the HD-map
lanes around the route, and perceived objects with constant-velocity
prediction.  Privileged simulator state never enters here; the diagnostic
tools Q read it from recordings instead.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import List, Optional, Tuple

import numpy as np

from relay.library.geometry import Polyline, box_corners

STATIC_SPEED_MPS = 0.3


def _to_frame(points: np.ndarray, x: float, y: float, heading: float) -> np.ndarray:
    """Express ``points`` in the frame whose origin is ``(x, y)`` and whose +y axis has ``heading``."""
    fwd = np.array([math.sin(heading), math.cos(heading)])
    right = np.array([math.cos(heading), -math.sin(heading)])
    d = np.asarray(points, dtype=np.float64) - np.array([x, y])
    return np.stack([d @ right, d @ fwd], axis=-1)


@dataclass(frozen=True)
class Limits:
    """Vehicle limits the planned motion must respect."""

    accel_mps2: float = 3.5           # what System 0 can deliver from a standstill
    decel_mps2: float = 4.0           # comfortable braking
    hard_decel_mps2: float = 8.0      # full braking
    reverse_accel_mps2: float = 2.0
    max_steer_deg: float = 35.0       # front-wheel angle used for planning
    lat_accel_mps2: float = 4.0       # sideways acceleration of a planned lane move
    hard_lat_accel_mps2: float = 7.0  # sideways acceleration of an emergency dodge
    wheelbase_m: float = 2.85
    length_m: float = 4.9
    width_m: float = 2.1


@dataclass(frozen=True)
class Ego:
    speed_mps: float = 0.0            # signed, + forward
    limits: Limits = Limits()


@dataclass(frozen=True)
class Lane:
    center: Polyline                  # ordered along the ego's direction of travel
    width_m: float = 3.5
    flow: str = "same"                # same | opposing | unknown: traffic direction relative to the ego
    drivable: bool = True             # False for shoulders, sidewalks, parking

    def reframe(self, x: float, y: float, heading: float) -> "Lane":
        return replace(self, center=Polyline(_to_frame(self.center.points, x, y, heading)))

    def contains(self, xy, margin_m: float = 0.0) -> bool:
        _s, d = self.center.project(xy)
        return abs(d) <= 0.5 * self.width_m + margin_m


@dataclass(frozen=True)
class Obj:
    id: str
    kind: str                         # vehicle | pedestrian | static
    x: float
    y: float
    heading: float = 0.0              # from +y toward +x
    length_m: float = 4.5
    width_m: float = 2.0
    vx: float = 0.0                   # m/s, ego-local axes
    vy: float = 0.0

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    @property
    def static(self) -> bool:
        return self.speed < STATIC_SPEED_MPS

    def corners(self) -> np.ndarray:
        return box_corners(self.x, self.y, self.heading, self.length_m, self.width_m)

    def at(self, dt: float) -> "Obj":
        return replace(self, x=self.x + self.vx * dt, y=self.y + self.vy * dt)

    def reframe(self, x: float, y: float, heading: float) -> "Obj":
        (nx, ny), = _to_frame(np.array([[self.x, self.y]]), x, y, heading)
        (nvx, nvy), = _to_frame(np.array([[self.vx, self.vy]]), 0.0, 0.0, heading)
        return replace(self, x=float(nx), y=float(ny), heading=self.heading - heading,
                       vx=float(nvx), vy=float(nvy))


@dataclass(frozen=True)
class Span:
    """Stretch of a lane occupied by one or more objects, in lane stations."""

    rear_s: float
    front_s: float
    objects: Tuple[Obj, ...]


@dataclass(frozen=True)
class Scene:
    ego: Ego
    route_lane: Lane
    left: Optional[Lane] = None
    right: Optional[Lane] = None
    objects: Tuple[Obj, ...] = ()
    t: float = 0.0                    # seconds since the scene was observed
    speed_limit_mps: Optional[float] = None   # the road's speed limit from the map, when perception reports it
    occluders: Optional[Tuple[Tuple[float, float], ...]] = None   # where the front radars get standing returns
                                                                 # close by (None: not measured)

    # -- lanes ---------------------------------------------------------------
    def lane(self, side: str) -> Optional[Lane]:
        """The adjacent lane on ``side`` ("left" or "right"), or ``None`` if there is no driving lane there."""
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        return self.left if side == "left" else self.right

    def reframe(self, x: float, y: float, heading: float, speed_mps: Optional[float] = None) -> "Scene":
        """The same scene seen from an ego at ``(x, y, heading)`` of the current frame."""
        opt = lambda lane: None if lane is None else lane.reframe(x, y, heading)
        ego = self.ego if speed_mps is None else replace(self.ego, speed_mps=speed_mps)
        return replace(self, ego=ego, route_lane=self.route_lane.reframe(x, y, heading),
                       left=opt(self.left), right=opt(self.right),
                       objects=tuple(o.reframe(x, y, heading) for o in self.objects),
                       occluders=None if self.occluders is None else
                       tuple((float(a), float(b)) for a, b in _to_frame(np.array(self.occluders, dtype=float).reshape(-1, 2),
                                                                        x, y, heading)))

    # -- prediction ----------------------------------------------------------
    def advance(self, dt: float) -> "Scene":
        """Constant-velocity prediction of every object ``dt`` seconds ahead."""
        if abs(dt) < 1e-9:
            return self
        return replace(self, objects=tuple(o.at(dt) for o in self.objects), t=self.t + dt)

    # -- lane occupancy --------------------------------------------------------
    def occupancy(self, lane: Lane, obj: Obj, margin_m: float = 0.0,
                  half_width_m: Optional[float] = None) -> Optional[Tuple[float, float]]:
        """Stations ``(rear_s, front_s)`` covered by ``obj`` if it intrudes into ``lane``.

        By default the whole lane width (plus ``margin_m``) counts; with
        ``half_width_m`` only a corridor of that half-width around the centerline.
        """
        row = self._lane_table(lane).get(id(obj))
        if row is None:                              # an object that is not part of this scene
            s, d = lane.center.project_many(obj.corners())
            row = (float(s.min()), float(s.max()), float(d.min()), float(d.max()))
        s_min, s_max, d_min, d_max = row
        half = 0.5 * lane.width_m + margin_m if half_width_m is None else half_width_m
        if d_min >= half or d_max <= -half:
            return None
        return s_min, s_max

    def _lane_table(self, lane: Lane) -> dict:
        """Extent of every object of the scene along and across ``lane`` (computed once per scene and lane)."""
        cache = self.__dict__.get("_tables")
        if cache is None:
            cache = {}
            object.__setattr__(self, "_tables", cache)
        hit = cache.get(id(lane.center))
        if hit is None or hit[0] is not lane.center:
            table = {}
            if self.objects:
                s, d = lane.center.project_many(self._corners().reshape(-1, 2))
                s, d = s.reshape(-1, 4), d.reshape(-1, 4)
                rows = np.stack([s.min(axis=1), s.max(axis=1), d.min(axis=1), d.max(axis=1)], axis=1).tolist()
                table = {id(o): tuple(r) for o, r in zip(self.objects, rows)}
            hit = cache[id(lane.center)] = (lane.center, table)
        return hit[1]

    def _corners(self) -> np.ndarray:
        """Corners of every object, ``[N, 4, 2]`` (computed once per scene)."""
        corners = self.__dict__.get("_corner_table")
        if corners is None:
            corners = (np.stack([o.corners() for o in self.objects]) if self.objects else np.zeros((0, 4, 2)))
            object.__setattr__(self, "_corner_table", corners)
        return corners

    def obstruction(self, lane: Lane, from_s: float, within_m: float = 40.0,
                    merge_gap_m: float = 12.0, static_only: bool = True) -> Optional[Span]:
        """Nearest obstruction ahead in ``lane``.

        Objects separated by less than ``merge_gap_m`` (a row of cones, a
        construction site) are merged into one span, because the vehicle cannot
        return to the lane between them.
        """
        hits = []
        for o in self.objects:
            if static_only and not o.static:
                continue
            occ = self.occupancy(lane, o)
            if occ is not None and occ[1] > from_s:
                hits.append((occ[0], occ[1], o))
        hits.sort(key=lambda h: h[0])
        if not hits or hits[0][0] - from_s > within_m:
            return None
        rear, front, members = hits[0][0], hits[0][1], [hits[0][2]]
        for r, f, o in hits[1:]:
            if r - front > merge_gap_m:
                break
            front = max(front, f)
            members.append(o)
        return Span(rear_s=rear, front_s=front, objects=tuple(members))

    def side_room(self, xy, side: str) -> float:
        """Sideways room from the body edge at ``xy`` to the edge of the drivable surface."""
        lane = self.route_lane
        sign = -1.0 if side == "left" else 1.0
        _s, d = lane.center.project(xy)
        room = 0.5 * lane.width_m - sign * d - 0.5 * self.ego.limits.width_m
        neighbour = self.lane(side)
        if neighbour is not None and neighbour.drivable:
            room += neighbour.width_m
        return room

    def free_distance(self, x: float, y: float, heading: float, *, backward: bool = False,
                      width_m: Optional[float] = None, max_m: float = 30.0) -> float:
        """Distance from ``(x, y)`` along the heading (or against it) to the first object.

        The corridor is ``width_m`` wide (ego width by default).  Measured from the
        reference point, so subtract half the vehicle length for bumper distance.
        """
        width = self.ego.limits.width_m if width_m is None else width_m
        fwd = np.array([math.sin(heading), math.cos(heading)]) * (-1.0 if backward else 1.0)
        right = np.array([fwd[1], -fwd[0]])
        if not self.objects:
            return max_m
        rel = self._corners() - np.array([x, y])
        lon, lat = rel @ fwd, rel @ right                                    # [N, 4]
        inside = ~((lat.max(axis=1) < -0.5 * width) | (lat.min(axis=1) > 0.5 * width) | (lon.max(axis=1) < 0.0))
        if not inside.any():
            return max_m
        return float(min(max_m, max(0.0, float(lon.min(axis=1)[inside].min()))))

    def time_until_occupied(self, lane: Lane, s_lo: float, s_hi: float, horizon_s: float = 20.0,
                            static_half_width_m: Optional[float] = None) -> float:
        """Seconds until stations ``[s_lo, s_hi]`` of ``lane`` are occupied.

        0 if the stretch is occupied now, ``inf`` if nothing reaches it within
        ``horizon_s``.  Objects move at constant velocity.  A moving object
        counts wherever it is in the lane.  A standing one counts only if it
        reaches into the corridor ``static_half_width_m`` either side of the
        centerline (default: the whole lane): something standing at the lane
        edge narrows the lane without closing it.
        """
        best = math.inf
        for o in self.objects:
            occ = self.occupancy(lane, o, half_width_m=static_half_width_m if o.static else None)
            if occ is None:
                continue
            rear, front = occ
            if front >= s_lo and rear <= s_hi:
                return 0.0
            if o.static:
                continue
            mid = 0.5 * (rear + front)
            t = lane.center.tangent(np.asarray(mid))
            v_s = o.vx * t[0] + o.vy * t[1]
            if rear > s_hi and v_s < -STATIC_SPEED_MPS:
                best = min(best, (rear - s_hi) / -v_s)
            elif front < s_lo and v_s > STATIC_SPEED_MPS:
                best = min(best, (s_lo - front) / v_s)
        return best if best <= horizon_s else math.inf


def straight_lane(offset_right_m: float = 0.0, width_m: float = 3.5, flow: str = "same",
                  length_m: float = 120.0, behind_m: float = 30.0, drivable: bool = True) -> Lane:
    """A straight lane parallel to the ego heading (for tests and map-less fallbacks)."""
    pts = np.array([[offset_right_m, -behind_m], [offset_right_m, length_m]])
    return Lane(center=Polyline(pts), width_m=width_m, flow=flow, drivable=drivable)
