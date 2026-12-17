"""Hand a library version to the inference-time harness (AgenticDriving), without editing it.

Where the harness asks for a recovery plan, and what the bridge answers
------------------------------------------------------------------------
In the E_0 configuration (``temporal_tree_search``) a primitive's arguments are
not chosen by System 2.  For every candidate primitive the orchestrator

1. builds a grid of argument profiles from the primitive's action spec
   (``build_temporal_profile_tree``),
2. materializes each profile (``materialize_recovery_action_profile``) and
   scores it with the PDMS verifier,
3. offers System 2 only the primitives with a passing profile, and executes the
   cached plan of the best one (System 2 picks the primitive and is told to copy
   the numbers).

The bridge takes over each of these for the primitives the library defines:

* ``build_temporal_profile_tree`` returns the library's grid over its installed
  ranges (:func:`relay.library.search.grid`), the same grid the proxy searches;
  each profile carries the library arguments under ``relay_args`` and, for the
  two numbers the harness's spec and prompt know (``target_speed_mps``,
  ``lateral_distance_m``), the values of the matching library arguments;
* ``materialize_recovery_action_profile`` unrolls the library primitive with the
  profile's arguments on a :class:`Scene` built from ``info``
  (:func:`scene_from_info`) and returns its 0.5 s rows;
* ``get_recovery_sequence_action_specs`` and ``recovery_lateral_distance_range``
  report the library's ranges for those two numbers, so the prompt and the
  parser of System 2's answer agree with the library;
* ``materialize_recovery_sequence`` (one-step sequences) and
  ``materialize_recovery_primitive`` (the older single-primitive path) are
  answered from the library too, with System 2's numbers mapped onto the
  library arguments.

The harness keeps everything else: the verifier, the choice among primitives,
the hold, System 0.  A primitive the library does not define goes to the
harness's own code.

:func:`write_overlay` puts this behind a ``sitecustomize`` module in a
directory of its own.  Starting the evaluator with that directory on
``PYTHONPATH`` and ``RELAY_LIBRARY`` set swaps the functions in when the
harness modules are imported; without the variable nothing changes.  Every plan
the library makes is appended to ``$RELAY_TRACE_DIR/primitives.jsonl``
(arguments, transitions, status), the per-invocation part of a failure trace.

Every primitive the harness proposes goes through these entry points (its own
lane-bypass and HD-map lane-change paths were removed from AgenticDriving on 12/15),
so with a library installed every recovery trajectory comes from the library.

Closed-loop execution (``RELAY_CLOSED_LOOP=1``, for the primitives named in
``RELAY_CLOSED_LOOP_PRIMITIVES``, default ``lane_bypass,back_bypass``): the harness holds a
committed plan and plays it open loop.  With the flag the bridge also wraps the
hold's per-tick step (``RecoveryHoldMixin._step_recovery_hold``): it runs the
primitive as an :class:`~relay.library.execute.Execution` on the live perceived
scene, so a step's outgoing edge is decided on live perception when the step
ends, interrupt edges fire on every tick, and the remaining plan replaces the
one the hold plays (re-verified when it moves).  The hold's own guards (NC,
DAC, stalled phase) still apply.  Without the flag the plan is made once per
commit, and guards act only at planning time.
"""
from __future__ import annotations

import json
import math
import os
import threading
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from relay.library.execute import Execution, Plan, unroll
from relay.library.geometry import Polyline
from relay.library.scene import Ego, Lane, Limits, Obj, Scene, straight_lane
from relay.library.search import TREE_BUDGET, grid
from relay.library.store import Library, load_library

MIN_POSES = 16                    # RECOVERY_MIN_GEN_POSES of the harness: a held plan is never shorter
_SIDED = {"lane_bypass": "lane_bypass", "lane": "lane_change", "swerve": "swerve", "back": "back",
          "back_bypass": "back_bypass"}
_PLAIN = ("creep", "creep_back", "three_point", "brake", "wait")
_FLOW = {"same_direction": "same", "same": "same", "opposing": "opposing"}
_KIND = {"vehicle": "vehicle", "pedestrian": "pedestrian", "walker": "pedestrian"}
HARNESS_ARGS = {"target_speed_mps": "speed_mps", "lateral_distance_m": "lateral_m"}   # spec key -> library arg
GRID_KIND = "relay_grid"


def ladder_to_library(name: str) -> Tuple[Optional[str], Dict[str, Any]]:
    """Harness ladder name -> (library primitive, categorical arguments)."""
    for side in ("left", "right"):
        if name.endswith("_" + side):
            return _SIDED.get(name[: -len(side) - 1]), {"side": side}
    return (name if name in _PLAIN else None), {}


# --------------------------------------------------------------------------- scene
def _polyline(raw: Any) -> Optional[Polyline]:
    try:
        pts = np.asarray(raw, dtype=np.float64)[:, :2]
        if pts.ndim == 2 and len(pts) >= 2 and np.isfinite(pts).all():
            return Polyline(pts)
    except (TypeError, ValueError, IndexError):
        pass
    return None


def _extend_back(line: Polyline, behind_m: float = 30.0) -> Polyline:
    """Lane descriptors start at the ego; primitives that reverse need the lane behind it too."""
    first, tangent = line.points[0], line.tangent(np.asarray(0.0))
    return Polyline(np.vstack([first - behind_m * tangent, line.points]))


def _ego_frame(info: Mapping[str, Any]) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Ego position, forward and right unit vectors in the CARLA world.

    ``ego_rot`` is ``[roll, pitch, yaw]`` in radians; the world is left-handed (yaw turns +x toward +y).
    """
    try:
        pos = np.asarray(info["ego_pos"], dtype=np.float64).reshape(-1)[:2]
        yaw = float(np.asarray(info["ego_rot"], dtype=np.float64).reshape(-1)[2])
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    forward = np.array([math.cos(yaw), math.sin(yaw)])
    return pos, forward, np.array([-forward[1], forward[0]])


def _agents(privileged_info: Any) -> Sequence[Mapping[str, Any]]:
    agents = privileged_info
    if isinstance(privileged_info, Mapping):
        agents = privileged_info.get("agents") or privileged_info.get("objects") or []
    return [a for a in (agents or []) if isinstance(a, Mapping)]


def scene_from_info(info: Mapping[str, Any], privileged_info: Any = None,
                    limits: Optional[Limits] = None) -> Scene:
    """The scene a primitive is given at inference time, in the ego frame (x right, y forward)."""
    limits = limits or Limits()
    try:
        speed = float(info.get("ego_velo") or 0.0)
    except (TypeError, ValueError):
        speed = 0.0
    flows = info.get("adjacent_lane_flows") if isinstance(info, Mapping) else None
    flows = flows if isinstance(flows, Mapping) else {}
    route: Optional[Lane] = None
    sides: Dict[str, Optional[Lane]] = {"left": None, "right": None}
    for side in ("left", "right"):
        d = flows.get(side)
        if not isinstance(d, Mapping):
            continue
        source = _polyline(d.get("source_centerline_local_xy"))
        if route is None and source is not None:
            width = d.get("source_lane_width_m", d.get("lane_width_m")) or 3.5
            route = Lane(_extend_back(source), float(width), "same", True)
        flow = _FLOW.get(str(d.get("flow") or "unknown").lower())
        target = _polyline(d.get("target_centerline_local_xy"))
        if flow is None or target is None:
            continue                               # no driving lane on that side, or its direction is unknown
        width = d.get("target_lane_width_m", d.get("lane_width_m")) or 3.5
        sides[side] = Lane(_extend_back(target), float(width), flow, True)
    if route is None:
        route = straight_lane()                    # no map around the ego: its own heading stands in

    objects: List[Obj] = []
    frame = _ego_frame(info)
    for k, a in enumerate(_agents(privileged_info)):
        try:
            length, width = (float(v) for v in (a.get("agent_extent") or (4.5, 2.0))[:2])
            local = a.get("agent_pos_local")
            heading_world = float(a.get("agent_heading", 0.0) or 0.0)
            vel_world = np.asarray(a.get("agent_vel_vec") or (0.0, 0.0), dtype=np.float64).reshape(-1)[:2]
            if frame is None:
                if local is None:
                    continue
                x, y = (float(v) for v in np.asarray(local, dtype=np.float64).reshape(-1)[:2])
                heading, vx, vy = 0.0, 0.0, 0.0
            else:
                pos, forward, right = frame
                if local is not None:
                    x, y = (float(v) for v in np.asarray(local, dtype=np.float64).reshape(-1)[:2])
                else:
                    rel = np.asarray(a["agent_pos_world"], dtype=np.float64).reshape(-1)[:2] - pos
                    x, y = float(rel @ right), float(rel @ forward)
                ego_yaw = math.atan2(forward[1], forward[0])
                heading = heading_world - ego_yaw            # both yaws turn the same way as "toward +x right"
                vx, vy = float(vel_world @ right), float(vel_world @ forward)
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        kind = _KIND.get(str(a.get("object_type", "vehicle")).lower(), "static")
        objects.append(Obj(str(a.get("agent_id", k)), kind, x, y, heading, max(length, 0.2), max(width, 0.2), vx, vy))
    return Scene(Ego(speed, limits), route, sides["left"], sides["right"], tuple(objects))


# --------------------------------------------------------------------------- plans
def plan_arrays(plan: Plan, output_num_poses: int) -> Tuple[np.ndarray, np.ndarray]:
    """A plan as the harness's ``(trajectory, states)``.

    As the harness's own primitives do, a plan longer than ``output_num_poses``
    is returned whole, and a shorter one is padded by repeating its last pose
    at rest (to at least ``MIN_POSES`` rows, the harness's own minimum).
    """
    rows = plan.rows()
    traj = np.asarray(rows["xy"], dtype=np.float64).reshape(-1, 2)
    states = np.stack([rows["speed"], rows["steer"]], axis=1) if len(traj) else np.zeros((0, 2))
    missing = max(int(output_num_poses), MIN_POSES) - len(traj)
    if missing > 0 and len(traj):
        traj = np.vstack([traj, np.repeat(traj[-1][None, :], missing, axis=0)])
        states = np.vstack([states, np.zeros((missing, 2))])
    return traj.astype(np.float32), states.astype(np.float32)


class Bridge:
    """Answers the harness's primitive calls from one library version."""

    def __init__(self, library: Library, trace_dir: Optional[Path] = None) -> None:
        self.library = library
        self.trace_dir = Path(trace_dir) if trace_dir else None
        # async selection commits a plan materialized some ticks earlier: keep the last few thousand
        self._recent: "deque[Tuple[str, Dict[str, Any], np.ndarray]]" = deque(maxlen=4000)
        # set while the harness builds its candidate batch: it stacks every candidate into one
        # array, so each plan is cut to the length it asked for (the whole plan stays in _recent)
        self._batch = threading.local()

    # ------------------------------------------------------------ closed-loop execution
    def _match_committed(self, name: str, states: Any) -> Optional[Dict[str, Any]]:
        if states is None:
            return None
        want = np.asarray(states, dtype=np.float32)
        for ladder, values, have in reversed(self._recent):
            if ladder != name:
                continue
            n = min(len(want), len(have))
            if n and np.allclose(want[:n], have[:n], atol=1e-4):
                return values
        return None

    def _adopt(self, orch: Any, hold: Dict[str, Any], plan: Plan, info: Mapping[str, Any]) -> None:
        """Make the hold play ``plan`` (expressed in the live ego frame) from now on."""
        traj, states = plan_arrays(plan, int(hold.get("output_num_poses", 6)))
        pose = orch._info_to_pose(info)
        hold["world_plan"] = np.asarray(orch._local_plan_to_world(traj, pose), dtype=np.float32)
        hold["states"] = states
        hold["start_ts"] = float(info.get("timestamp", 0.0))
        hold["prog"] = 0
        hold["phase_start_prog"] = 0
        hold["phase_start_ego_pos"] = None
        hold.pop("phase_blocked_since_ts", None)
        hold["execute_seconds"] = max(len(traj), 1) * float(hold.get("plan_dt_sec", 0.5))

    def _verified(self, orch: Any, plan: Plan, hold: Mapping[str, Any], info: Mapping[str, Any],
                  privileged_info: Any) -> bool:
        verifier = getattr(orch, "verifier", None)
        if verifier is None:
            return True
        traj, states = plan_arrays(plan, int(hold.get("output_num_poses", 6)))
        if not np.any(np.abs(states[:, 0]) > 0.05):
            return True                                    # standing still needs no approval
        vinfo = dict(info)
        vinfo["privileged_agents"] = privileged_info
        try:
            score = float(verifier.score(np.asarray(traj, dtype=np.float32), vinfo))
        except Exception:
            return False
        return score >= float(getattr(orch, "verifier_threshold", 0.43))

    def hold_tick(self, orch: Any, info: Mapping[str, Any], privileged_info: Any) -> None:
        """Called before the harness plays a committed hold for one tick: run the library primitive
        closed loop.  At the first tick the committed plan is matched to its arguments and an
        :class:`Execution` starts; afterwards each tick re-evaluates the guards on the live scene,
        and whenever the remaining plan changes it replaces the one the hold plays.  A changed plan
        that moves must pass the verifier; if it does not, the step that just ended is repeated
        (for lane_bypass: keep waiting) or, without such a loop, the hold ends."""
        hold = getattr(orch, "_recovery_hold", None)
        if not hold:
            return
        name = str(hold.get("name", ""))
        now = float(info.get("timestamp", 0.0) or 0.0)
        cl = hold.get("_relay_cl")
        if cl is None:
            if hold.get("_relay_cl_checked"):
                return
            hold["_relay_cl_checked"] = True
            if not any(name.startswith(p) for p in CLOSED_LOOP_PRIMITIVES):
                return
            try:
                prim, fixed = self.resolve(name)
            except KeyError:
                return
            values = self._match_committed(name, hold.get("states"))
            if values is None:
                self._log_event(name, "closed_loop_unmatched", info)
                return
            scene = scene_from_info(info, privileged_info)
            ex = Execution(prim, scene, values, ranges=self.library.range_of(prim.name))
            if not ex.plan.ok or not ex.plan.samples or not self._verified(orch, ex.plan, hold, info,
                                                                            privileged_info):
                self._log(name + "@closed_loop_declined", ex.plan, info)
                return                                   # keep playing the committed plan open loop
            hold["_relay_cl"] = {"ex": ex, "last_ts": now}
            self._adopt(orch, hold, ex.plan, info)
            self._log(name + "@closed_loop_start", ex.plan, info)
            return
        ex: Execution = cl["ex"]
        dt = now - float(cl["last_ts"])
        if dt <= 0.0:
            return
        cl["last_ts"] = now
        scene = scene_from_info(info, privileged_info)
        before = ex.plan
        plan = ex.tick(scene, dt)
        if not ex.replanned:
            return
        if not self._verified(orch, plan, hold, info, privileged_info):
            ended = before.segments[before.segment_at(ex.t - dt) or 0].step if before.segments else None
            loop = next((e for e in ex.primitive.out(ended) if e.dst_name == ended and e.guard_name == "always"),
                        None) if ended else None
            self._log(name + "@closed_loop_rejected", plan, info)
            if loop is None:
                hold["execute_seconds"] = 0.0             # ends the hold this tick
                return
            ex._replan(scene, after=ended, take=loop)
            plan = ex.plan
        self._adopt(orch, hold, plan, info)
        self._log(name + "@closed_loop", plan, info)

    def _log_event(self, ladder_name: str, event: str, info: Mapping[str, Any]) -> None:
        if self.trace_dir is None:
            return
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        with open(self.trace_dir / "primitives.jsonl", "a") as fh:
            fh.write(json.dumps({"primitive": ladder_name, "event": event, "frame": info.get("frame"),
                                 "timestamp": info.get("timestamp")}, default=str) + "\n")

    def menu(self) -> Dict[str, str]:
        """Ladder names the library can answer, with the signature System 2 would be shown."""
        out = {}
        for name, prim in self.library.primitives.items():
            stem = {v: k for k, v in _SIDED.items()}.get(name)
            sides = next((a.options for a in prim.args if a.name == "side"), None) if stem else None
            for key in ([f"{stem}_{s}" for s in sides] if sides else [name]):
                out[key] = prim.signature(self.library.range_of(name))
        return out

    def resolve(self, ladder_name: str):
        """``(library primitive, categorical values)`` for a ladder name; ``KeyError`` if the library lacks it."""
        name, values = ladder_to_library(str(ladder_name))
        if name is None or name not in self.library.primitives:
            raise KeyError(ladder_name)                # not ours: the caller falls back to the harness's own
        return self.library[name], values

    def _plan(self, ladder_name: str, values: Mapping[str, Any], info: Mapping[str, Any], privileged_info: Any,
              output_num_poses: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        prim, fixed = self.resolve(ladder_name)
        scene = scene_from_info(info, privileged_info)
        full = {**dict(values), **fixed}
        plan = unroll(prim, scene, full, ranges=self.library.range_of(prim.name))
        self._log(ladder_name, plan, info)
        if not plan.ok or not plan.samples:
            return None
        out = plan_arrays(plan, output_num_poses)
        # remember what was materialized at this moment, so a committed plan can be matched to its
        # arguments when the hold starts (closed-loop execution)
        self._recent.append((str(ladder_name), full, out[1]))
        if getattr(self._batch, "active", False):
            n = max(int(output_num_poses), MIN_POSES)
            out = (out[0][:n], out[1][:n])
        return out

    def harness_values(self, ladder_name: str, numbers: Mapping[str, Any]) -> Dict[str, float]:
        """System 2's numbers (``target_speed_mps``, ``lateral_distance_m``) as library arguments."""
        prim, _ = self.resolve(ladder_name)
        names = {a.name for a in prim.args}
        return {HARNESS_ARGS[k]: float(v) for k, v in numbers.items()
                if k in HARNESS_ARGS and v is not None and HARNESS_ARGS[k] in names}

    def materialize(self, *, primitive_name: str, info: Mapping[str, Any], privileged_info: Any = None,
                    output_num_poses: int = 6, lateral_distance_m: Optional[float] = None,
                    **_unused) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """``materialize_recovery_primitive``."""
        values = self.harness_values(primitive_name, {"lateral_distance_m": lateral_distance_m})
        return self._plan(primitive_name, values, info, privileged_info, output_num_poses)

    def materialize_profile(self, *, action: str, profile: Mapping[str, Any], info: Mapping[str, Any],
                            privileged_info: Any = None, output_num_poses: int = 6,
                            **_unused) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """``materialize_recovery_action_profile`` for a profile of :meth:`profiles`."""
        if profile.get("profile_kind") != GRID_KIND:
            raise KeyError(action)
        return self._plan(action, dict(profile.get("relay_args") or {}), info, privileged_info, output_num_poses)

    def materialize_sequence(self, *, steps: Sequence[Mapping[str, Any]], info: Mapping[str, Any],
                             privileged_info: Any = None, output_num_poses: int = 6,
                             **_unused) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """``materialize_recovery_sequence`` for a one-step sequence."""
        if len(steps) != 1:
            raise KeyError("multi-step sequence")
        action = str(steps[0].get("action") or "")
        values = self.harness_values(action, steps[0])
        return self._plan(action, values, info, privileged_info, output_num_poses)

    def profiles(self, action: str, spec: Mapping[str, Any], budget: int = TREE_BUDGET) -> List[Dict[str, Any]]:
        """``build_temporal_profile_tree``: the library's grid over its installed ranges."""
        prim, _ = self.resolve(action)
        out = []
        for args in grid(prim, self.library.range_of(prim.name), budget):
            profile: Dict[str, Any] = {"profile_kind": GRID_KIND, "relay_args": dict(args),
                                       "duration_sec": float(spec.get("fixed_duration_sec", 0.0) or 0.0),
                                       "start_delay_sec": 0.0}
            for key, arg in HARNESS_ARGS.items():
                if key in spec:
                    profile[key] = args.get(arg)
            out.append(profile)
        return out

    def spec_ranges(self, action: str, spec: Mapping[str, Any]) -> Dict[str, Any]:
        """An action spec with the library's ranges for the numbers the harness exposes."""
        prim, _ = self.resolve(action)
        ranges = self.library.range_of(prim.name)
        out = dict(spec)
        for key, arg in HARNESS_ARGS.items():
            if key in out and arg in ranges:
                out[key] = tuple(float(v) for v in ranges[arg])
        return out

    def _log(self, ladder_name: str, plan: Plan, info: Mapping[str, Any]) -> None:
        if self.trace_dir is None:
            return
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        row = {"primitive": ladder_name, "library": self.library.digest, "frame": info.get("frame"),
               "args": plan.args, "status": plan.status, "reason": plan.reason,
               "duration_s": round(plan.duration, 2), "path": plan.path(),
               "transitions": [[round(t.t, 2), t.src, t.dst, t.guard, t.interrupt] for t in plan.transitions]}
        with open(self.trace_dir / "primitives.jsonl", "a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")


# --------------------------------------------------------------------------- hooking into the harness
TARGETS = ("agenticdriving.orchestrator", "agenticdriving.planners.fallback_rule_based.provider",
           "agenticdriving.planners.bridgedrive.static_recovery", "agenticdriving.orchestration.recovery.hold")


def _mark(fn, original):
    fn._relay_bridge = True
    fn._relay_original = original
    return fn


def _wrap(name: str, original, bridge: "Bridge"):
    """The bridged version of one harness function (``original`` answers what the library does not define)."""
    if name == "materialize_recovery_primitive":
        def fn(**kwargs):
            try:
                return bridge.materialize(**kwargs)
            except KeyError:
                return original(**kwargs)
    elif name == "materialize_recovery_action_profile":
        def fn(**kwargs):
            try:
                return bridge.materialize_profile(**kwargs)
            except KeyError:
                return original(**kwargs)
    elif name == "materialize_recovery_sequence":
        def fn(**kwargs):
            try:
                return bridge.materialize_sequence(**kwargs)
            except KeyError:
                return original(**kwargs)
    elif name == "build_temporal_profile_tree":
        def fn(*, action, spec, budget, **kwargs):
            try:
                return bridge.profiles(str(action), spec, int(budget))
            except KeyError:
                return original(action=action, spec=spec, budget=budget, **kwargs)
    elif name == "get_primitive_proposals_and_scores":
        def fn(*args, **kwargs):
            bridge._batch.active = True
            try:
                return original(*args, **kwargs)
            finally:
                bridge._batch.active = False
    elif name == "get_recovery_sequence_action_specs":
        def fn(*args, **kwargs):
            specs = original(*args, **kwargs)
            out = {}
            for action, spec in specs.items():
                try:
                    out[action] = bridge.spec_ranges(action, spec)
                except KeyError:
                    out[action] = spec
            return out
    elif name == "recovery_lateral_distance_range":
        def fn(primitive_name, *args, **kwargs):
            static = original(primitive_name, *args, **kwargs)
            if static is None:
                return None
            try:
                prim, _ = bridge.resolve(str(primitive_name))
            except KeyError:
                return static
            lo_hi = bridge.library.range_of(prim.name).get("lateral_m")
            return static if lo_hi is None else (float(lo_hi[0]), float(lo_hi[1]))
    else:
        raise ValueError(name)
    fn.__name__ = fn.__qualname__ = name
    return _mark(fn, original)


PATCHED = ("materialize_recovery_primitive", "materialize_recovery_action_profile", "materialize_recovery_sequence",
           "get_primitive_proposals_and_scores", "build_temporal_profile_tree", "get_recovery_sequence_action_specs", "recovery_lateral_distance_range")


CLOSED_LOOP_PRIMITIVES = tuple(p for p in os.environ.get("RELAY_CLOSED_LOOP_PRIMITIVES", "lane_bypass,back_bypass").split(",") if p)


def _closed_loop_enabled() -> bool:
    return os.environ.get("RELAY_CLOSED_LOOP", "0") not in ("", "0", "false", "False")


def _wrap_hold(original, bridge: "Bridge"):
    def _step_recovery_hold(self, info, privileged_info):
        try:
            bridge.hold_tick(self, info, privileged_info)
        except Exception:
            import logging
            logging.getLogger(__name__).exception("relay closed-loop hold tick failed; playing the committed plan")
        return original(self, info, privileged_info)
    return _mark(_step_recovery_hold, original)


def patch_module(module: Any, bridge: Bridge) -> List[str]:
    """Replace the harness functions an imported module holds; returns the names it replaced."""
    done = []
    mixin = getattr(module, "RecoveryHoldMixin", None)
    if mixin is not None and _closed_loop_enabled():
        original = mixin.__dict__.get("_step_recovery_hold")
        if original is not None and not getattr(original, "_relay_bridge", False):
            mixin._step_recovery_hold = _wrap_hold(original, bridge)
            done.append("RecoveryHoldMixin._step_recovery_hold")
    for name in PATCHED:
        original = getattr(module, name, None)
        if original is None or getattr(original, "_relay_bridge", False):
            continue
        setattr(module, name, _wrap(name, original, bridge))
        done.append(name)
    return done


def install(library_dir: Optional[str] = None, trace_dir: Optional[str] = None) -> Optional[Bridge]:
    """Patch the harness modules now if they are imported, and as soon as they are otherwise.

    Does nothing unless a library is named (argument or ``RELAY_LIBRARY``).
    """
    import importlib.abc
    import importlib.util
    import sys

    library_dir = library_dir or os.environ.get("RELAY_LIBRARY")
    if not library_dir:
        return None
    bridge = Bridge(load_library(Path(library_dir)), trace_dir or os.environ.get("RELAY_TRACE_DIR"))
    for name in TARGETS:
        if name in sys.modules:
            patch_module(sys.modules[name], bridge)

    class _Loader(importlib.abc.Loader):
        def __init__(self, inner):
            self.inner = inner

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)
            patch_module(module, bridge)

        def __getattr__(self, name):                  # get_source, get_code, ...: the real loader's
            return getattr(self.inner, name)

    class _Finder(importlib.abc.MetaPathFinder):
        busy = False

        def find_spec(self, name, path=None, target=None):
            if name not in TARGETS or _Finder.busy:
                return None
            _Finder.busy = True
            try:
                spec = importlib.util.find_spec(name)
            finally:
                _Finder.busy = False
            if spec is None or spec.loader is None:
                return None
            spec.loader = _Loader(spec.loader)
            return spec

    sys.meta_path.insert(0, _Finder())
    return bridge


def write_overlay(directory: Path) -> Dict[str, str]:
    """Write the ``sitecustomize`` overlay; returns the environment that activates it for one library.

    The caller adds ``RELAY_LIBRARY`` (and optionally ``RELAY_TRACE_DIR``).
    """
    from relay.paths import RELAY_ROOT

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sitecustomize.py").write_text(
        '"""Generated by relay.library.bridge.write_overlay: routes recovery primitives to a Relay library.\n\n'
        'Inactive unless RELAY_LIBRARY names a library directory."""\n'
        "import os\n"
        "import sys\n\n"
        'if os.environ.get("RELAY_LIBRARY"):\n'
        f"    sys.path.insert(0, {str(RELAY_ROOT)!r})\n"
        "    from relay.library import bridge\n\n"
        "    bridge.install()\n")
    return {"PYTHONPATH": str(directory)}
