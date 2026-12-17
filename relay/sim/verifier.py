"""The onboard verifier in the proxy: which plans the vehicle would accept, and which arguments it picks.

On the vehicle every primitive plan passes the PDMS verifier before System 0
tracks it, and with the temporal tree search of E_0 the verifier is also what
picks a primitive's arguments: it scores a grid of profiles over the
primitive's ranges and keeps the best one that passes
(:mod:`relay.library.search`).  A primitive with no passing profile is not
offered to System 2; a plan that fails is not executed, and routing falls back.

This module puts that layer into the proxy.  It does not re-implement the
verifier: it builds AgenticDriving's own ``PDMSVerifier`` from the E_0 source
snapshot with the ``verifier:`` section of the E_0 config, and feeds it the
inputs it gets on the vehicle:

* ``info``: ego pose, rotation, speed and box in CARLA world coordinates, and
  the agents the vehicle perceived (``privileged_agents``; in the 0923 run these
  are the sensor-based ``final_agents``, which is also what the proxy scene is
  built from);
* the HD-map lane-tier probe (DAC and LK), here a port of
  ``build_lane_tier_probe`` onto the offline town map, or for synthetic scenes
  the same rule over the scene's own lanes;
* the route reference for EP, here the scene's route lane.

Acceptance is the harness's rule for recovery leaves with
``recovery.hd_map_endpoint_only``: score >= threshold and an endpoint DAC of 1.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from relay.library.bridge import plan_arrays
from relay.library.execute import unroll
from relay.library.scene import Scene
from relay.library.search import TREE_BUDGET, grid, pick
from relay.library.spec import Primitive
from relay.paths import E0_CONFIG, use_e0_source

OUTPUT_NUM_POSES = 6             # SparseDriveV2 plan length (3 s at 0.5 s); the harness pads recovery plans to 16
ALLOWED_OUT_DISTANCE_M = 0.5     # OutsideRouteLanesTest.ALLOWED_OUT_DISTANCE, as in build_lane_tier_probe
EP_PACE_MPS = 5.0                # ep_expected_speed_mps default (the E_0 config does not set it)
EGO_HEIGHT_M = 1.5
KIND_TO_TYPE = {"vehicle": "vehicle", "pedestrian": "pedestrian", "static": "static"}

_ids = itertools.count(1)


# --------------------------------------------------------------------------- configuration
@lru_cache(maxsize=1)
def e0_settings() -> Tuple[Dict[str, Any], bool]:
    """``(verifier section, recovery.hd_map_endpoint_only)`` of the E_0 config."""
    import yaml

    cfg = yaml.safe_load(open(E0_CONFIG))
    recovery = ((cfg.get("agenticdriving") or {}).get("recovery") or {})
    verifier = dict(cfg.get("verifier") or {})
    verifier["debug"] = False                    # no per-step debug files from proxy rollouts
    return verifier, bool(recovery.get("hd_map_endpoint_only", False))


# --------------------------------------------------------------------------- frames
@dataclass(frozen=True)
class Frame:
    """CARLA world pose of the proxy frame's origin (proxy frame: x right, y forward)."""

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0                 # radians, CARLA: +x toward +y
    z: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0

    def to_world(self, px, py):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        px, py = np.asarray(px, dtype=np.float64), np.asarray(py, dtype=np.float64)
        # forward = (c, s), right = (-s, c)
        return self.x + py * c - px * s, self.y + py * s + px * c

    def to_local(self, wx, wy):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = np.asarray(wx, dtype=np.float64) - self.x, np.asarray(wy, dtype=np.float64) - self.y
        return -dx * s + dy * c, dx * c + dy * s          # (right, forward)

    def vector_to_world(self, vx: float, vy: float) -> Tuple[float, float]:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return vy * c - vx * s, vy * s + vx * c


# --------------------------------------------------------------------------- lane-tier probes
class MapProbe:
    """``build_lane_tier_probe`` of the harness on an offline ``carla.Map`` (same tiers, same LK details)."""

    def __init__(self, carla_map, carla_module) -> None:
        self.map, self.carla = carla_map, carla_module
        lt = carla_module.LaneType
        self.surface = lt.Shoulder | lt.Median | lt.Border | lt.Bidirectional | lt.Stop | lt.Biking

    def details(self, points_world) -> Dict[str, np.ndarray]:
        carla = self.carla
        pts = np.asarray(points_world, dtype=np.float64)
        n = len(pts)
        tiers = np.ones(n)
        lat_dev = np.zeros(n)
        width = np.full(n, np.nan)
        skip = np.zeros(n, dtype=bool)
        center = np.full((n, 2), np.nan)
        for i, p in enumerate(pts):
            loc = carla.Location(x=float(p[0]), y=float(p[1]), z=float(p[2]) if len(p) > 2 else 0.0)
            drive = self.map.get_waypoint(loc, lane_type=carla.LaneType.Driving)
            park = self.map.get_waypoint(loc, lane_type=carla.LaneType.Parking)
            if drive is None:
                skip[i] = True
            else:
                w = drive.transform.location
                lat_dev[i] = math.hypot(loc.x - w.x, loc.y - w.y)
                width[i] = float(drive.lane_width)
                center[i] = (float(w.x), float(w.y))
                if drive.is_junction:
                    skip[i] = True
            d_drive = loc.distance(drive.transform.location) if drive is not None else math.inf
            d_park = loc.distance(park.transform.location) if park is not None else math.inf
            if d_drive >= d_park:
                dist, lane_w = d_park, (park.lane_width if park is not None else 0.0)
            else:
                dist, lane_w = d_drive, drive.lane_width
            if dist <= lane_w / 2 + ALLOWED_OUT_DISTANCE_M:
                continue
            surface = self.map.get_waypoint(loc, project_to_road=False, lane_type=self.surface)
            tiers[i] = 0.5 if surface is not None else 0.0
        return {"tiers": tiers, "lat_dev_m": lat_dev, "lane_width_m": width, "lk_skip": skip,
                "lane_center_xy": center}

    def __call__(self, points_world) -> np.ndarray:
        return self.details(points_world)["tiers"]


class LaneProbe:
    """The same tiers over a scene's own lanes (synthetic scenes have no town map).

    1.0 within half a lane width plus 0.5 m of a drivable lane's centerline,
    0.5 within a non-drivable lane, 0.0 elsewhere.
    """

    def __init__(self, scene: Scene, frame: Frame) -> None:
        self.frame = frame
        self.lanes = [lane for lane in (scene.route_lane, scene.left, scene.right) if lane is not None]

    def _nearest(self, lane, x: float, y: float) -> Tuple[float, Tuple[float, float]]:
        pts = np.asarray(lane.center.points if hasattr(lane.center, "points") else lane.center, dtype=np.float64)
        best, at = math.inf, (float(pts[0, 0]), float(pts[0, 1]))
        for a, b in zip(pts[:-1], pts[1:]):
            ab = b - a
            t = 0.0 if not ab.any() else float(np.clip(np.dot((x, y) - a, ab) / np.dot(ab, ab), 0.0, 1.0))
            q = a + t * ab
            d = math.hypot(x - q[0], y - q[1])
            if d < best:
                best, at = d, (float(q[0]), float(q[1]))
        return best, at

    def details(self, points_world) -> Dict[str, np.ndarray]:
        pts = np.asarray(points_world, dtype=np.float64)
        n = len(pts)
        tiers, lat_dev, width = np.zeros(n), np.zeros(n), np.full(n, np.nan)
        skip, center = np.zeros(n, dtype=bool), np.full((n, 2), np.nan)
        lx, ly = self.frame.to_local(pts[:, 0], pts[:, 1])
        for i in range(n):
            nearest = None
            for lane in self.lanes:
                d, at = self._nearest(lane, float(lx[i]), float(ly[i]))
                if lane.drivable:
                    if nearest is None or d < nearest[0]:
                        nearest = (d, at, lane.width_m)
                    if d <= lane.width_m / 2 + ALLOWED_OUT_DISTANCE_M:
                        tiers[i] = 1.0
                elif d <= lane.width_m / 2 and tiers[i] < 0.5:
                    tiers[i] = 0.5
            if nearest is None:
                skip[i] = True
                continue
            lat_dev[i], width[i] = nearest[0], nearest[2]
            center[i] = self.frame.to_world(nearest[1][0], nearest[1][1])
        return {"tiers": tiers, "lat_dev_m": lat_dev, "lane_width_m": width, "lk_skip": skip,
                "lane_center_xy": center}

    def __call__(self, points_world) -> np.ndarray:
        return self.details(points_world)["tiers"]


# --------------------------------------------------------------------------- what the verifier is given
@dataclass
class Context:
    """Everything the verifier reads about one moment: ``info``, the lane probe, the route reference."""

    info: Dict[str, Any]
    probe: Callable
    route_xy: np.ndarray
    frame: Frame


def _polyline(lane) -> np.ndarray:
    c = lane.center
    return np.asarray(c.points if hasattr(c, "points") else c, dtype=np.float64)


def context(scene: Scene, frame: Frame, probe: Callable,
            start: Tuple[float, float, float] = (0.0, 0.0, 0.0), speed: Optional[float] = None) -> Context:
    """The verifier's view of ``scene`` (proxy frame) with the ego at ``start`` (proxy frame) moving at ``speed``."""
    sx, sy, sh = start
    (wx,), (wy,) = (np.atleast_1d(v) for v in frame.to_world([sx], [sy]))
    yaw = frame.yaw + sh                         # proxy heading turns +y toward +x, CARLA yaw +x toward +y: same sense
    lim = scene.ego.limits
    v = abs(scene.ego.speed_mps if speed is None else speed)
    agents = []
    for o in scene.objects:
        (ax,), (ay,) = (np.atleast_1d(u) for u in frame.to_world([o.x], [o.y]))
        vwx, vwy = frame.vector_to_world(o.vx, o.vy)
        agents.append({"agent_id": o.id, "object_type": KIND_TO_TYPE.get(o.kind, "static"),
                       "agent_pos_world": [float(ax), float(ay), frame.z],
                       "agent_heading": float(frame.yaw + o.heading),
                       "agent_extent": [float(o.length_m), float(o.width_m), EGO_HEIGHT_M],
                       "agent_velo": float(math.hypot(o.vx, o.vy)),
                       "agent_vel_vec": [float(vwx), float(vwy)]})
    info = {"timestamp": float(next(_ids)),     # unique: the verifier caches obstacles per timestamp
            "frame_index": None,
            "ego_pos": np.array([wx, wy, frame.z], dtype=np.float32),
            "ego_rot": np.array([frame.roll, frame.pitch, yaw], dtype=np.float32),
            "ego_velo": float(v),
            "ego_box": np.array([wx, wy, frame.z, lim.length_m, lim.width_m, EGO_HEIGHT_M, yaw], dtype=np.float32),
            "privileged_agents": agents}
    rx, ry = frame.to_world(_polyline(scene.route_lane)[:, 0], _polyline(scene.route_lane)[:, 1])
    return Context(info, probe, np.stack([rx, ry], axis=1), frame)


# --------------------------------------------------------------------------- the verifier
@dataclass
class Check:
    score: float
    accepted: bool
    gates: Dict[str, float] = field(default_factory=dict)
    soft: Dict[str, float] = field(default_factory=dict)
    flags: Tuple[str, ...] = ()


class OnboardVerifier:
    """AgenticDriving's PDMS verifier as configured for E_0."""

    def __init__(self) -> None:
        use_e0_source()
        from agenticdriving.verifiers import create_verifier
        from agenticdriving.verifiers.ego_progress import EgoProgressReference

        cfg, self.endpoint_only = e0_settings()
        self.threshold = float(cfg.get("threshold", 0.43))
        self._ep = EgoProgressReference
        self.v = create_verifier(SimpleNamespace(), plan_dt_sec=0.5, verifier_cfg=cfg)
        if self.v is None:
            raise RuntimeError("the E_0 config has no verifier")

    def check(self, traj: np.ndarray, ctx: Context) -> Check:
        self.v._lane_tier_probe = ctx.probe
        self.v._ep_reference = self._ep(ctx.route_xy, pace_speed_mps=EP_PACE_MPS) if len(ctx.route_xy) > 1 else None
        self.v._ep_reference_factory = None
        score = float(self.v.score(np.asarray(traj, dtype=np.float32), ctx.info))
        last = getattr(self.v, "last_result", None)
        gates = {k: float(v) for k, v in (getattr(last, "gates", {}) or {}).items()}
        soft = {k: float(v) for k, v in (getattr(last, "soft", {}) or {}).items()}
        flags = []
        if score < self.threshold:
            flags.append("below_verifier_threshold")
        if self.endpoint_only and gates.get("dac", 1.0) < 1.0:
            flags.append("footprint_offroad")
        return Check(score, not flags, gates, soft, tuple(flags))


@lru_cache(maxsize=1)
def verifier() -> OnboardVerifier:
    return OnboardVerifier()


# --------------------------------------------------------------------------- the onboard choice
@dataclass
class Leaf:
    args: Dict[str, Any]
    check: Optional[Check]           # None: the primitive produced no plan for these arguments
    execute_s: float = 0.0


@dataclass
class Choice:
    args: Optional[Dict[str, Any]]   # None: no profile passed (the primitive is not offered)
    leaves: List[Leaf]

    @property
    def feasible(self) -> int:
        return sum(1 for l in self.leaves if l.check is not None and l.check.accepted)

    def scorecard(self) -> Dict[str, Any]:
        best = next((l for l in self.leaves if l.args == self.args), None)
        return {"eligible": self.args is not None, "feasible": self.feasible, "expanded": len(self.leaves),
                "best_score": None if best is None or best.check is None else round(best.check.score, 4)}


def _execute_s(states: np.ndarray) -> float:
    active = np.flatnonzero(np.any(np.abs(np.asarray(states)[:, :2]) > 1e-4, axis=1))
    return float((int(active[-1]) + 1) * 0.5) if active.size else 0.0


def check_plan(primitive: Primitive, scene: Scene, values: Mapping[str, Any], ranges: Mapping[str, Any],
               ctx: Context) -> Leaf:
    """Plan once from ``scene`` (ego frame) and verify it."""
    plan = unroll(primitive, scene, values, ranges=ranges)
    if not plan.ok or not plan.samples:
        return Leaf(dict(values), None)
    traj, states = plan_arrays(plan, OUTPUT_NUM_POSES)
    return Leaf(dict(values), verifier().check(traj, ctx), _execute_s(states))


def choose(primitive: Primitive, scene: Scene, values: Mapping[str, Any], ranges: Mapping[str, Any],
           ctx: Context, budget: int = TREE_BUDGET) -> Choice:
    """Search the argument grid as the harness does and return the profile it would execute."""
    leaves = [check_plan(primitive, scene, {**values, **profile}, ranges, ctx)
              for profile in grid(primitive, ranges, budget)]
    rows = [(l.args, l.check.score if l.check else 0.0, bool(l.check and l.check.accepted)) for l in leaves]
    if primitive.name == "lane_bypass":
        # the harness prefers, among safety-equivalent passing leaves, the one that returns soonest
        ok = [i for i, r in enumerate(rows) if r[2]]
        if ok:
            floor = lambda i: min(leaves[i].check.gates.values(), default=1.0)
            for key in (floor, lambda i: leaves[i].check.soft.get("ttc", 1.0),
                        lambda i: leaves[i].check.soft.get("lk", 1.0)):
                top = max(key(i) for i in ok)
                ok = [i for i in ok if key(i) >= top - 1e-3]
            i = min(ok, key=lambda i: (leaves[i].execute_s, -rows[i][1]))
            return Choice(leaves[i].args, leaves)
    i = pick(rows)
    return Choice(None if i is None else leaves[i].args, leaves)


# --------------------------------------------------------------------------- per case
def frame_of(case, world) -> Tuple[Frame, Callable]:
    """World pose of a case's proxy frame and the lane probe to use with it."""
    if case.source == "synthetic":
        frame = Frame()
        return frame, LaneProbe(world.base, frame)
    from relay.sim import scenes
    from relay.sim.cases import run_of

    run = run_of(case.source)
    det = scenes._record_at(scenes.telemetry(case.episode, run), case.frame)
    roll, pitch = _rotation(case.episode, det.frame, str(run))
    frame = Frame(world.origin[0], world.origin[1], world.origin[2], det.z, roll, pitch)
    town = scenes.town_map()
    return frame, MapProbe(town.map, town._carla)


@lru_cache(maxsize=64)
def _rotation(episode: str, frame: int, run: str) -> Tuple[float, float]:
    import json
    from relay.sim.scenes import _scenario_dir

    with open(_scenario_dir(Path(run) / "episodes" / episode) / "perception_telemetry.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("consumed_frame_index") == frame:
                rot = r.get("ego_rot") or (0.0, 0.0, 0.0)
                return float(rot[0]), float(rot[1])
    return 0.0, 0.0
