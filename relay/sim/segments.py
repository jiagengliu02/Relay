"""Recovery segments of an episode and their planned-vs-driven comparison.

A segment starts at a commit frame (``selected_source == "recovery:<p>"``) and
covers the following ``recovery_hold:<p>`` frames.  ``recovery_wait:<p>``
frames before a commit are the latched traffic wait of a lane bypass.

The committed plan is an ego-local ``[x_right, y_fwd]`` path whose row ``k``
is the pose ``(k + 1) * PLAN_DT`` after the commit (VehicleSim appends a pose
after each step).  Comparing it with the driven poses separates a maneuver
that was planned badly from one that was tracked badly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np

from relay.sim.trace import FRAME_DT, EpisodeTrace, local_to_world, world_to_local, wrap

PLAN_DT = 0.5
FRAMES_PER_ROW = int(round(PLAN_DT / FRAME_DT))


@dataclass
class RecoverySegment:
    primitive: str
    commit_frame: int
    end_frame: int                 # last frame still owned by this segment
    hold_frames: int               # commit + hold frames actually executed
    next_source: str               # what took over (brake, another primitive, expert)
    wait_frames_before: int        # latched recovery_wait frames right before the commit
    planned_rows: int
    planned_duration_sec: float    # rows until the plan stops moving
    aborted: bool                  # control left the primitive before the plan finished
    # planned-vs-driven, evaluated at plan rows that were reached
    max_long_lag_m: Optional[float] = None
    max_lat_err_m: Optional[float] = None
    max_heading_err_deg: Optional[float] = None
    end_long_lag_m: Optional[float] = None
    end_lat_err_m: Optional[float] = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _moving_rows(plan: np.ndarray, eps: float = 0.05) -> int:
    """Number of rows until the plan's last movement (padding repeats the end)."""
    step = np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], plan]), axis=0), axis=1)
    moving = np.flatnonzero(step > eps)
    return int(moving[-1] + 1) if len(moving) else 0


def recovery_segments(trace: EpisodeTrace) -> List[RecoverySegment]:
    out: List[RecoverySegment] = []
    src = trace.source
    n = len(src)
    i = 0
    while i < n:
        s = src[i]
        if not s.startswith("recovery:"):
            i += 1
            continue
        prim = s.split(":", 1)[1]
        j = i + 1
        while j < n and src[j] == f"recovery_hold:{prim}":
            j += 1
        wait = 0
        k = i - 1
        while k >= 0 and src[k] == f"recovery_wait:{prim}":
            wait += 1
            k -= 1
        commit = int(trace.frame[i])
        plan = trace.plans.get(commit)
        rows = 0 if plan is None else len(plan)
        moving = 0 if plan is None else _moving_rows(plan)
        executed = j - i
        seg = RecoverySegment(
            primitive=prim,
            commit_frame=commit,
            end_frame=int(trace.frame[j - 1]),
            hold_frames=executed,
            next_source=src[j] if j < n else "<end>",
            wait_frames_before=wait,
            planned_rows=rows,
            planned_duration_sec=moving * PLAN_DT,
            aborted=bool(moving and executed < moving * FRAMES_PER_ROW),
        )
        if plan is not None and moving and len(trace.pose_frame) > 1:
            _compare(trace, seg, plan, moving)
        out.append(seg)
        i = j
    return out


def _compare(trace: EpisodeTrace, seg: RecoverySegment, plan: np.ndarray, moving: int) -> None:
    """Fill planned-vs-driven errors in the commit frame for rows reached in time."""
    pose0 = trace.pose_at(np.array([seg.commit_frame]))[0]
    reached = min(moving, seg.hold_frames // FRAMES_PER_ROW)
    if reached <= 0:
        return
    rows = np.arange(reached)
    frames = seg.commit_frame + (rows + 1) * FRAMES_PER_ROW
    driven = trace.pose_at(frames)
    driven_local = world_to_local(driven[:, :2], pose0)
    planned = plan[:reached]
    # lag along the plan's direction of travel, lateral error across it
    tangent = np.diff(np.vstack([[0.0, 0.0], plan[: reached + 1]]), axis=0)[:reached]
    norm = np.linalg.norm(tangent, axis=1, keepdims=True)
    tangent = np.where(norm > 1e-6, tangent / np.maximum(norm, 1e-6), np.array([[0.0, 1.0]]))
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
    delta = driven_local - planned
    long_lag = -(delta * tangent).sum(axis=1)
    lat = (delta * normal).sum(axis=1)
    # chassis heading, not travel direction: a reversing row moves along -heading
    backward = tangent[:, 1] < 0.0
    chassis = np.where(backward[:, None], -tangent, tangent)
    plan_heading = np.arctan2(chassis[:, 0], chassis[:, 1])  # from +y toward +x
    driven_heading = wrap(driven[:, 2] - pose0[2])
    head_err = np.degrees(np.abs(wrap(driven_heading - plan_heading)))
    seg.max_long_lag_m = float(np.max(long_lag))
    seg.max_lat_err_m = float(np.max(np.abs(lat)))
    seg.max_heading_err_deg = float(np.max(head_err))
    seg.end_long_lag_m = float(long_lag[-1])
    seg.end_lat_err_m = float(lat[-1])
