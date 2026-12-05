"""The diagnostic tools Q: fixed, privileged queries over one rollout record.

Every tool is a pure function of a :class:`relay.sim.trace.FailureTrace` and
returns plain JSON.  "Privileged" means the tools read the simulator's truth:
objects the vehicle had not perceived, the exact clearance to each of them, the
driven pose at every tick.  A primitive never sees any of this; the proposer M
does, while it works out why a maneuver failed.  The set is fixed: a repairer
learns *when to call what* (its plays), never new tools.

``measure`` is also how a candidate's prediction is checked: the same quantity
is read on the rehearsal traces of the parent and of the candidate.

Quantities (per tick; ``where`` picks the ticks and how they are reduced):

=====================  ===========================================  ==========
``heading_error_deg``  |driven - planned heading|                    end / max
``across_error_m``     |sideways gap| between driven and planned     end / max
``along_error_m``      |gap along the planned heading| (lag)         end / max
``speed_mps``          driven speed, unsigned                        max
``clearance_m``        gap between the ego box and the nearest
                       object that is really there (0 = contact)     min
``plan_clearance_m``   the same for the *planned* pose               min
``lane_offset_m``      |offset| of the ego centre from the route
                       lane centerline                               end / max
``edge_margin_m``      how far inside the drivable lanes the
                       outermost ego corner is (negative = outside)  min
``time_s``             time spent                                    sum
=====================  ===========================================  ==========

``where`` is ``""`` (the whole maneuver), a step name (all passes through that
step), optionally followed by ``:end``, ``:max``, ``:min`` or ``:mean``.  The
default reduction is the one in the last column; for a step, ``end / max``
quantities are read at the end of its last pass, for the whole maneuver as the
maximum.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from relay.library.geometry import box_corners, boxes_overlap

QUANTITIES = ("heading_error_deg", "across_error_m", "along_error_m", "speed_mps", "clearance_m",
              "plan_clearance_m", "lane_offset_m", "edge_margin_m", "time_s")
_DEFAULT = {"heading_error_deg": "end", "across_error_m": "end", "along_error_m": "end",
            "lane_offset_m": "end", "speed_mps": "max", "clearance_m": "min", "plan_clearance_m": "min",
            "edge_margin_m": "min", "time_s": "sum"}
REDUCTIONS = ("end", "max", "min", "mean", "sum")
TICK = 0.05


# --------------------------------------------------------------------------- geometry
def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    u = float(np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + u * ab)))


def box_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Distance between two convex quads ([4, 2] corners); 0 when they overlap."""
    if boxes_overlap(a, b):
        return 0.0
    best = math.inf
    for p, q in ((a, b), (b, a)):
        for corner in p:
            for i in range(4):
                best = min(best, _seg_dist(corner, q[i], q[(i + 1) % 4]))
    return best


def _ego_box(trace, x: float, y: float, heading: float) -> np.ndarray:
    lim = trace.world.base.ego.limits
    return box_corners(x, y, heading, lim.length_m, lim.width_m)


def _nearest(trace, t: float, pose: Tuple[float, float, float]) -> Tuple[float, Optional[str]]:
    box = _ego_box(trace, *pose)
    lim = trace.world.base.ego.limits
    reach = 0.5 * math.hypot(lim.length_m, lim.width_m)
    best, who = math.inf, None
    for obj in trace.world.truth(t).objects:
        far = math.hypot(obj.x - pose[0], obj.y - pose[1]) - reach - 0.5 * math.hypot(obj.length_m, obj.width_m)
        if far >= best:
            continue
        gap = box_gap(box, obj.corners())
        if gap < best:
            best, who = gap, obj.id
    return best, who


def _edge_margin(trace, pose: Tuple[float, float, float]) -> float:
    base = trace.world.base
    lanes = [lane for lane in (base.route_lane, base.left, base.right) if lane is not None and lane.drivable]
    margin = math.inf
    for corner in _ego_box(trace, *pose):
        inside = max(0.5 * lane.width_m - abs(lane.center.project(corner)[1]) for lane in lanes)
        margin = min(margin, inside)
    return margin


# --------------------------------------------------------------------------- per-tick values
def _value(trace, quantity: str, k) -> float:
    if quantity in ("heading_error_deg", "across_error_m", "along_error_m"):
        fwd = (math.sin(k.plan_heading), math.cos(k.plan_heading))
        dx, dy = k.x - k.plan_x, k.y - k.plan_y
        if quantity == "along_error_m":
            return abs(dx * fwd[0] + dy * fwd[1])
        if quantity == "across_error_m":
            return abs(dx * fwd[1] - dy * fwd[0])
        return abs(math.degrees((k.heading - k.plan_heading + math.pi) % (2.0 * math.pi) - math.pi))
    if quantity == "speed_mps":
        return abs(k.speed)
    if quantity == "clearance_m":
        return _nearest(trace, k.t, (k.x, k.y, k.heading))[0]
    if quantity == "plan_clearance_m":
        return _nearest(trace, k.t, (k.plan_x, k.plan_y, k.plan_heading))[0]
    if quantity == "lane_offset_m":
        return abs(trace.world.base.route_lane.center.project((k.x, k.y))[1])
    if quantity == "edge_margin_m":
        return _edge_margin(trace, (k.x, k.y, k.heading))
    raise ValueError(f"unknown quantity {quantity!r}; choose from {QUANTITIES}")


def _window(trace, where: str) -> Tuple[List[int], str, Optional[int]]:
    """Tick indices selected by ``where``, the reduction asked for ('' if none), and the end tick."""
    step, _, how = where.partition(":")
    if how and how not in REDUCTIONS:
        raise ValueError(f"unknown reduction {how!r}; choose from {REDUCTIONS}")
    ticks = trace.episode.ticks
    if not step:
        return list(range(len(ticks))), how, (len(ticks) - 1 if ticks else None)
    passes = [p for p in trace.passes() if p[0] == step]
    idx = [i for _, a, b in passes for i in range(a, b + 1)]
    return idx, how, (passes[-1][2] if passes else None)


def measure(trace, quantity: str, where: str = "") -> float:
    """One number; ``nan`` when the selected step never ran."""
    if quantity not in QUANTITIES:
        raise ValueError(f"unknown quantity {quantity!r}; choose from {QUANTITIES}")
    idx, how, end = _window(trace, where)
    if not idx:
        return math.nan
    step = where.partition(":")[0]
    how = how or _DEFAULT[quantity]
    if how == "end" and not step:
        how = "max"
    ticks = trace.episode.ticks
    if quantity == "time_s":
        return len(idx) * TICK
    if how == "end":
        return _value(trace, quantity, ticks[end])
    stride = 2 if quantity in ("clearance_m", "plan_clearance_m", "edge_margin_m") and len(idx) > 40 else 1
    values = [_value(trace, quantity, ticks[i]) for i in idx[::stride]]
    if stride > 1:
        values.append(_value(trace, quantity, ticks[idx[-1]]))
    return float({"max": max, "min": min, "mean": lambda v: sum(v) / len(v), "sum": sum}[how](values))


def series(trace, quantity: str, t0: float = 0.0, t1: Optional[float] = None, every_s: float = 0.5) -> Dict[str, Any]:
    """``quantity`` sampled every ``every_s`` seconds between ``t0`` and ``t1``."""
    ticks = trace.episode.ticks
    t1 = ticks[-1].t if (t1 is None and ticks) else (t1 or 0.0)
    stride = max(1, int(round(every_s / TICK)))
    rows = [{"t": round(k.t, 2), "step": k.step, "value": round(_value(trace, quantity, k), 3)}
            for k in ticks[::stride] if t0 - 1e-9 <= k.t <= t1 + 1e-9]
    return {"quantity": quantity, "rows": rows[:200]}


# --------------------------------------------------------------------------- tools
def steps(trace) -> Dict[str, Any]:
    """Each stay in a step: when, and how far the driven pose was from the plan at its end."""
    ticks = trace.episode.ticks
    rows = []
    for name, a, b in trace.passes():
        k = ticks[b]
        rows.append({
            "step": name, "t0": round(ticks[a].t - TICK, 2), "t1": round(k.t, 2),
            "end_speed_mps": round(k.speed, 2), "end_plan_speed_mps": round(k.plan_speed, 2),
            "end_heading_error_deg": round(_value(trace, "heading_error_deg", k), 2),
            "end_across_error_m": round(_value(trace, "across_error_m", k), 2),
            "end_along_error_m": round(_value(trace, "along_error_m", k), 2),
            "max_abs_steer": round(max(abs(ticks[i].steer) for i in range(a, b + 1)), 2),
        })
    return {"passes": rows[:60], "more": max(0, len(rows) - 60)}


def transitions(trace) -> Dict[str, Any]:
    """Transitions the plans took, each with the guard that allowed it.

    The list concatenates the plan made at the start and every replan, so a
    transition predicted twice appears twice.
    """
    rows = [{"t": round(tr.t, 2), "from": tr.src, "to": tr.dst, "guard": tr.guard, "interrupt": tr.interrupt}
            for tr in trace.episode.transitions]
    return {"transitions": rows[:80], "more": max(0, len(rows) - 80), "replans": trace.episode.replans}


def objects(trace, t: float = 0.0) -> Dict[str, Any]:
    """Every object really present at time ``t`` (frame of the start pose), and whether the vehicle saw it."""
    seen = {o.id for o in trace.world.perceived(t).objects}
    rows = [{"id": o.id, "kind": o.kind, "x_right_m": round(o.x, 2), "y_forward_m": round(o.y, 2),
             "heading_deg": round(math.degrees(o.heading), 1), "length_m": round(o.length_m, 2),
             "width_m": round(o.width_m, 2), "vx_mps": round(o.vx, 2), "vy_mps": round(o.vy, 2),
             "perceived": o.id in seen}
            for o in trace.world.truth(t).objects]
    rows.sort(key=lambda r: math.hypot(r["x_right_m"], r["y_forward_m"]))
    return {"t": t, "objects": rows[:40], "more": max(0, len(rows) - 40)}


def lanes(trace) -> Dict[str, Any]:
    """The lanes around the start pose."""
    base = trace.world.base
    out = {}
    for name, lane in (("route", base.route_lane), ("left", base.left), ("right", base.right)):
        if lane is None:
            out[name] = None
            continue
        s, d = lane.center.project((0.0, 0.0))
        out[name] = {"width_m": round(lane.width_m, 2), "flow": lane.flow, "drivable": lane.drivable,
                     "ego_offset_m": round(d, 2), "length_ahead_m": round(lane.center.length - s, 1)}
    return out


def contact(trace) -> Dict[str, Any]:
    """How the rollout was cut short: what was touched, where on the ego, and what the plan had intended."""
    ep, ticks = trace.episode, trace.episode.ticks
    if ep.status != "cut" or not ticks:
        return {"contact": False, "outcome": ep.outcome, "status": ep.status}
    k = ticks[-1]
    out: Dict[str, Any] = {"contact": ep.hit is not None, "outcome": ep.outcome, "t": round(k.t, 2),
                           "step": _last_step(trace), "speed_mps": round(k.speed, 2),
                           "heading_error_deg": round(_value(trace, "heading_error_deg", k), 2),
                           "across_error_m": round(_value(trace, "across_error_m", k), 2),
                           "along_error_m": round(_value(trace, "along_error_m", k), 2)}
    if ep.hit is None:
        out["edge_margin_m"] = round(_edge_margin(trace, (k.x, k.y, k.heading)), 2)
        out["plan_edge_margin_m"] = round(_edge_margin(trace, (k.plan_x, k.plan_y, k.plan_heading)), 2)
        return out
    obj = next(o for o in trace.world.truth(k.t).objects if o.id == ep.hit)
    fwd = np.array([math.sin(k.heading), math.cos(k.heading)])
    right = np.array([math.cos(k.heading), -math.sin(k.heading)])
    rel = np.array([obj.x - k.x, obj.y - k.y])
    out.update({
        "object": {"id": obj.id, "kind": obj.kind, "speed_mps": round(obj.speed, 2),
                   "length_m": round(obj.length_m, 2), "width_m": round(obj.width_m, 2)},
        "object_ahead_m": round(float(rel @ fwd), 2), "object_right_m": round(float(rel @ right), 2),
        "perceived_at_start": ep.hit in {o.id for o in trace.world.perceived(0.0).objects},
        "perceived_at_contact": ep.hit in {o.id for o in trace.world.perceived(k.t).objects},
        "plan_gap_to_object_m": round(_plan_gap(trace, ep.hit), 2),
    })
    return out


def _last_step(trace) -> str:
    passes = trace.passes()
    return passes[-1][0] if passes else ""


def _plan_gap(trace, obj_id: str, last_s: float = 1.0) -> float:
    """Smallest gap between the *planned* ego box and one object over the last ``last_s`` seconds."""
    best = math.inf
    for k in trace.episode.ticks[-max(1, int(last_s / TICK)):]:
        obj = next((o for o in trace.world.truth(k.t).objects if o.id == obj_id), None)
        if obj is not None:
            best = min(best, box_gap(_ego_box(trace, k.plan_x, k.plan_y, k.plan_heading), obj.corners()))
    return best


PLAN_HIT_M = 0.10        # a planned box this close to the object counts as planned into it


def symptom(trace) -> str:
    """Label used to cluster failures; ``""`` for a rollout that did not fail.

    A collision or a departure from the road is split by *why the ego was
    there*: the plan itself went there (``planned``), the plan was clear but
    the vehicle did not follow it (``tracking``), or the object was not in the
    scene the primitive was given (``unseen``).
    """
    ep = trace.episode
    if ep.outcome == "collision":
        c = contact(trace)
        if not c["perceived_at_contact"]:
            return "collision/unseen"
        return "collision/planned" if c["plan_gap_to_object_m"] <= PLAN_HIT_M else "collision/tracking"
    if ep.outcome == "off_road":
        c = contact(trace)
        return "off_road/planned" if c["plan_edge_margin_m"] < 0.0 else "off_road/tracking"
    if ep.status == "timeout":
        return "timeout"
    return ""


def summary(trace) -> Dict[str, Any]:
    """The rollout in one record: how it ended, the path through the graph, the largest tracking errors."""
    ep = trace.episode
    path: List[str] = []
    for name, _a, _b in trace.passes():
        if not path or path[-1] != name:
            path.append(name)
    err = ep.tracking_error()
    return {
        "case": trace.case.id, "primitive": trace.case.primitive, "library": trace.library, "seed": trace.seed,
        "args": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ep.args.items()},
        "outcome": ep.outcome, "status": ep.status, "reason": ep.reason, "symptom": symptom(trace),
        "duration_s": round(ep.duration, 2), "hit": ep.hit, "start_contact": list(ep.start_contact),
        "path": path[:30], "last_step": _last_step(trace), "replans": ep.replans,
        "max_along_error_m": round(err["along_m"], 2), "max_across_error_m": round(err["across_m"], 2),
        "max_heading_error_deg": round(err["heading_deg"], 2),
        "start_speed_mps": round(trace.world.base.ego.speed_mps, 2),
        "objects": len(trace.world.tracks),
    }


TOOLS: Dict[str, Callable[..., Any]] = {
    "summary": summary, "steps": steps, "transitions": transitions, "objects": objects, "lanes": lanes,
    "contact": contact, "series": series,
    "measure": lambda trace, quantity, where="": {"quantity": quantity, "where": where,
                                                  "value": _json_float(measure(trace, quantity, where))},
}

# argument schema of each tool (name -> {argument: (type, description)}), used to build the model's tool list
SCHEMAS: Dict[str, Tuple[str, Dict[str, Tuple[str, str]]]] = {
    "summary": ("How the rollout ended, the path it took through the primitive's graph, and its largest "
                "tracking errors.", {}),
    "steps": ("Each stay in a step with its start and end time and the gap between driven and planned pose at "
              "its end.", {}),
    "transitions": ("Transitions the plan and its replans took, with the guard that allowed each.", {}),
    "objects": ("Ground-truth objects at time t in the frame of the start pose (x right, y forward), including "
                "objects the vehicle had not perceived.", {"t": ("number", "seconds since the primitive started")}),
    "lanes": ("Width, traffic direction and drivability of the route lane and its neighbours.", {}),
    "contact": ("What the ego touched (or where it left the road), where the object was relative to the ego, "
                "whether the vehicle had perceived it, and how close the planned path came to it.", {}),
    "series": ("A quantity sampled over time.",
               {"quantity": ("string", "one of " + ", ".join(QUANTITIES)),
                "t0": ("number", "start time, s"), "t1": ("number", "end time, s"),
                "every_s": ("number", "sampling interval, s")}),
    "measure": ("One number: a quantity reduced over the whole maneuver or over one step.",
                {"quantity": ("string", "one of " + ", ".join(QUANTITIES)),
                 "where": ("string", "'' for the whole maneuver, or a step name, optionally followed by "
                                     ":end, :max, :min or :mean")}),
}


def _json_float(v: float) -> Optional[float]:
    return None if (v is None or math.isnan(v) or math.isinf(v)) else round(float(v), 4)


def call(trace, tool: str, **kwargs) -> Any:
    if tool not in TOOLS:
        raise ValueError(f"unknown tool {tool!r}; choose from {sorted(TOOLS)}")
    return TOOLS[tool](trace, **kwargs)
