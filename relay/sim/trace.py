"""Read one AgenticDriving episode into arrays: the failure trace of the paper.

Sources (paths per layout in :mod:`relay.sim.layout`; both layouts are read):

* predictions (20 Hz; v2 ``trace/predictions.jsonl``, legacy
  ``scenarios/RouteScenario_<id>/predictions/NNNNN.json``): selected source,
  plan, applied control, ego speed, verifier verdict.
* perception telemetry (5 Hz, every 4th frame; v2 ``trace/perception.jsonl``,
  legacy ``perception_telemetry.jsonl``): ego world pose.
  ``ego_rot`` is ``[roll, pitch, yaw]`` in radians.
* System 2 decisions (v2 ``vlm/recovery_select/``, legacy ``recovery_select/``).

Frames, not timestamps, are the shared clock (CARLA runs at 20 Hz, 0.05 s).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from relay.sim.layout import Episode

FRAME_DT = 0.05


@dataclass
class EpisodeTrace:
    name: str
    scenario_dir: Path
    frame: np.ndarray                 # [N] int
    t: np.ndarray                     # [N] sim seconds
    source: List[str]                 # [N] selected_source
    speed: np.ndarray                 # [N] m/s (ego_velo, unsigned)
    throttle: np.ndarray              # [N] commanded at this frame (applied during the next tick)
    brake: np.ndarray                 # [N] commanded
    steer: np.ndarray                 # [N] commanded, normalized [-1, 1]
    applied_throttle: np.ndarray      # [N] pedals of the previous tick (as logged)
    applied_brake: np.ndarray
    applied_steer: np.ndarray
    target_speed: np.ndarray          # [N] controller target, NaN if absent
    verifier_passed: np.ndarray       # [N] bool
    plans: Dict[int, np.ndarray]      # frame -> [K, 2] ego-local [x_right, y_fwd] (commit frames only)
    pose_frame: np.ndarray            # [M] frames with a pose
    pose_xyyaw: np.ndarray            # [M, 3] world x, y, yaw (rad)
    pose_z: np.ndarray                # [M] world height (m)
    pose_pitch: np.ndarray            # [M] body pitch (rad)
    meta: Dict[str, object] = field(default_factory=dict)

    # -- pose access -------------------------------------------------------
    def pose_at(self, frames: np.ndarray) -> np.ndarray:
        """World ``[x, y, yaw]`` at arbitrary frames (linear, yaw unwrapped)."""
        frames = np.asarray(frames, dtype=np.float64)
        yaw = np.unwrap(self.pose_xyyaw[:, 2])
        out = np.stack(
            [
                np.interp(frames, self.pose_frame, self.pose_xyyaw[:, 0]),
                np.interp(frames, self.pose_frame, self.pose_xyyaw[:, 1]),
                np.interp(frames, self.pose_frame, yaw),
            ],
            axis=-1,
        )
        return out

    def index_of(self, frame: int) -> int:
        idx = int(np.searchsorted(self.frame, frame))
        if idx >= len(self.frame) or self.frame[idx] != frame:
            raise KeyError(frame)
        return idx


def _episode(episode_dir: Path) -> Episode:
    episode_dir = Path(episode_dir)
    return Episode(episode_dir.parent.parent, episode_dir.name)


def _scenario_dir(episode_dir: Path) -> Path:
    """Directory the agent wrote into (legacy: scenarios/RouteScenario_<id>/, v2: the episode dir)."""
    return _episode(episode_dir).scenario_dir


def _telemetry_file(scenario_dir: Path) -> Path:
    legacy = Path(scenario_dir) / "perception_telemetry.jsonl"
    return legacy if legacy.exists() else Path(scenario_dir) / "trace" / "perception.jsonl"


def _f(value, default=float("nan")) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def load_poses(scenario_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """5 Hz ego poses of a scenario: frames [M] and ``x, y, z, roll, pitch, yaw`` [M, 6] (rad)."""
    pf, pose = [], []
    tele = _telemetry_file(scenario_dir)
    if tele.exists():
        with open(tele) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    fi = int(r["consumed_frame_index"])
                    row = [float(v) for v in r["ego_pos"][:3]] + [float(v) for v in r["ego_rot"][:3]]
                except (KeyError, TypeError, ValueError, IndexError):
                    continue
                if len(row) == 6:
                    pf.append(fi)
                    pose.append(row)
    order = np.argsort(pf, kind="stable")
    return (np.asarray(pf, dtype=np.float64)[order],
            np.asarray(pose, dtype=np.float64).reshape(-1, 6)[order])


def load_episode(episode_dir: Path, keep_plans: str = "commit") -> EpisodeTrace:
    """Load an episode. ``keep_plans``: ``commit`` (recovery commits), ``all`` or ``none``."""
    episode_dir = Path(episode_dir)
    ep = _episode(episode_dir)
    sdir = ep.scenario_dir
    records = list(ep.predictions())
    n = len(records)
    frame = np.zeros(n, dtype=np.int64)
    t = np.zeros(n)
    speed = np.zeros(n)
    thr = np.zeros(n)
    brk = np.zeros(n)
    steer = np.zeros(n)
    athr = np.full(n, np.nan)
    abrk = np.full(n, np.nan)
    asteer = np.full(n, np.nan)
    tgt = np.full(n, np.nan)
    vpass = np.zeros(n, dtype=bool)
    source: List[str] = []
    plans: Dict[int, np.ndarray] = {}
    for i, d in enumerate(records):
        ctrl = d.get("control") or {}
        frame[i] = int(d["frame_index"])
        t[i] = _f(d.get("timestamp"), 0.0)
        src = str(d.get("selected_source") or "")
        source.append(src)
        speed[i] = _f(ctrl.get("ego_velo"), 0.0)
        thr[i] = _f(ctrl.get("throttle"), 0.0)
        brk[i] = _f(ctrl.get("brake"), 0.0)
        steer[i] = _f(ctrl.get("steer"), 0.0)
        athr[i] = _f(ctrl.get("applied_throttle"))
        abrk[i] = _f(ctrl.get("applied_brake"))
        asteer[i] = _f(ctrl.get("applied_steer"))
        tgt[i] = _f(ctrl.get("target_speed"))
        vpass[i] = bool(ctrl.get("verifier_passed", False))
        keep = keep_plans == "all" or (keep_plans == "commit" and src.startswith("recovery:"))
        if keep and d.get("selected_plan"):
            plans[int(frame[i])] = np.asarray(d["selected_plan"], dtype=np.float64)[:, :2]

    pf, pose = load_poses(sdir)
    return EpisodeTrace(
        name=episode_dir.name,
        scenario_dir=sdir,
        frame=frame,
        t=t,
        source=source,
        speed=speed,
        throttle=thr,
        brake=brk,
        steer=steer,
        applied_throttle=athr,
        applied_brake=abrk,
        applied_steer=asteer,
        target_speed=tgt,
        verifier_passed=vpass,
        plans=plans,
        pose_frame=pf,
        pose_xyyaw=pose[:, [0, 1, 5]],
        pose_z=pose[:, 2],
        pose_pitch=pose[:, 4],
    )


# ---------------------------------------------------------------------------
# geometry helpers (CARLA world is left-handed: yaw turns +x toward +y)
# ---------------------------------------------------------------------------
def local_to_world(local_xy: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """``[x_right, y_fwd]`` in the frame of ``pose = [x, y, yaw]`` -> world xy."""
    x0, y0, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    fwd = np.array([math.cos(yaw), math.sin(yaw)])
    right = np.array([-math.sin(yaw), math.cos(yaw)])
    local_xy = np.asarray(local_xy, dtype=np.float64)
    return np.array([x0, y0]) + local_xy[:, 1:2] * fwd + local_xy[:, 0:1] * right


def world_to_local(world_xy: np.ndarray, pose: np.ndarray) -> np.ndarray:
    x0, y0, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    d = np.asarray(world_xy, dtype=np.float64) - np.array([x0, y0])
    fwd = np.array([math.cos(yaw), math.sin(yaw)])
    right = np.array([-math.sin(yaw), math.cos(yaw)])
    return np.stack([d @ right, d @ fwd], axis=-1)


def wrap(angle: np.ndarray) -> np.ndarray:
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


# --------------------------------------------------------------------------- proxy rollouts
@dataclass
class FailureTrace:
    """One rollout of a library primitive on a case, with what is needed to question it.

    ``episode`` is the :class:`relay.sim.proxy_env.Episode` (planned and driven
    pose per tick, the step that owned each tick, the transitions taken) and
    ``world`` the rebuilt world, whose ``truth`` holds what the vehicle could
    not see.  The tools in :mod:`relay.structure.tools_q` are pure functions of
    this record.
    """

    case: Any                    # relay.sim.cases.Case
    library: str                 # digest of the library that was rolled out
    episode: Any
    world: Any
    seed: int = 0

    def passes(self) -> List[Tuple[str, int, int]]:
        """``(step, first tick, last tick)`` for each uninterrupted stay in a step, in order."""
        out: List[Tuple[str, int, int]] = []
        for i, k in enumerate(self.episode.ticks):
            name = k.step or ""
            if out and out[-1][0] == name:
                out[-1] = (name, out[-1][1], i)
            else:
                out.append((name, i, i))
        return [p for p in out if p[0]]
