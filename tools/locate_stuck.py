"""Locate the failure segments of hand-over runs that ended stuck.

A run that ends stuck behind a blockage never committed the maneuver that would
have got it out, so no collision points at a primitive.  This tool finds, from
the CARLA ground truth (``repro_log.jsonl``: every actor's pose and velocity at
every step), the moments the ego *could* have got out by borrowing the
adjacent lane, and asks the library what it answers there.

For every run of ``--name`` that ended stuck (arm A by default), from the
hand-over on, every ``--every`` agent steps:

* stopped: the ego moves slower than ``STOP_MPS``;
* blocked: a static prop's centre lies in the route lane ahead, within ``AHEAD_M``;
* lane: the map has a drivable lane on the left (its traffic direction is noted);
* gap: no moving vehicle reaches the left lane over the borrowed stretch
  (from the ego to ``PAST_M`` beyond the blocker) within ``GAP_S`` seconds
  (ground-truth positions and velocities, constant velocity);
* library: ``lane_bypass(side=left)`` unrolled over the argument grid on the
  scene the vehicle perceived at that frame: how many profiles plan, and the
  reason of the others.

A *located failure* is a frame that is stopped, blocked, has the lane and the
gap, and where the run still did not get out.  Each one also gets what the stack
perceived there (``perceived_view``): its own gap estimate, perceived movers that
are parked in the ground truth, and ``cause`` -- ``library`` only when the
perceived scene left the gap open too.  Written to
``artifacts/handover/<name>/stuck_frames.jsonl`` (one row per sampled frame) and
``stuck_summary.json`` (per run: the located frames and what the library said).

    python tools/locate_stuck.py --name custobs_r2 --episodes '^Base_CustomObstacles_'
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relay.paths import ARTIFACTS, LIBRARY_ROOT                     # noqa: E402

STOP_MPS = 0.5
AHEAD_M = 30.0
PAST_M = 15.0
GAP_S = 10.0
MOVING_MPS = 1.0
CAR = (4.6, 2.0)


def _ground_truth(run_dir: Path):
    from relay.sim import prefix_replay as px

    return {int(r["step"]): r for r in px.repro_log(run_dir)}


def _gt_objects(rec, origin):
    """Ground-truth actors other than the ego, as library objects in the frame of ``origin``."""
    from relay.library.scene import Obj
    from relay.sim.trace import world_to_local

    out = []
    for a in rec["actors"]:
        if a[0] == rec["ego_id"]:
            continue
        kind = "vehicle" if str(a[1]).startswith("vehicle.") else (
            "pedestrian" if str(a[1]).startswith("walker.") else "static")
        (lx, ly), = world_to_local(np.array([[a[2], a[3]]]), origin)
        (lvx, lvy), = world_to_local(np.array([[a[8], a[9]]]), (0.0, 0.0, origin[2]))
        moving = math.hypot(lvx, lvy) >= MOVING_MPS
        heading = math.atan2(lvx, lvy) if moving else 0.0
        length, width = CAR if kind == "vehicle" else ((0.6, 0.6) if kind == "pedestrian" else (1.0, 1.0))
        out.append(Obj(id=str(a[0]), kind=kind, x=float(lx), y=float(ly), heading=heading,
                       length_m=length, width_m=width, vx=float(lvx) if moving else 0.0,
                       vy=float(lvy) if moving else 0.0))
    return out


def _ego_speed(rec) -> float:
    for a in rec["actors"]:
        if a[0] == rec["ego_id"]:
            return math.hypot(a[8], a[9])
    return math.nan


_GAME = re.compile(r"Game time = ([0-9.]+)")
_NO_TRAJ = "primitive recovery candidate 'lane_bypass_left' produced no trajectory"
_TRIAL = re.compile(r"commit-hold trial primitive 'lane_bypass_left': verifier ([0-9.]+) \((pass|fail)\)")
_TREE = re.compile(r"temporal tree 'lane_bypass_left': selected=([0-9.]+).*?feasible=(\d+)/(\d+)")
_COMMIT = re.compile(r"committing primitive '([a-z_]+)'")
_VLM_DECLINED = "recovery VLM declined every supplied primitive"


def carla_queries(log: Path):
    """The recovery decisions of a run, from the agent log: what happened to lane_bypass_left at each.

    A decision is everything logged at one game time (the agent waits for the recovery query
    before it ticks again).  ``frame`` = game time x 20 - 1 (checked against the commit frames).
    """
    out, cur, t = [], None, None
    with open(log, errors="replace") as fh:
        for line in fh:
            m = _GAME.search(line)
            if m:
                t = float(m.group(1))
                cur = None
                continue
            if t is None:
                continue
            hit = (_NO_TRAJ in line, _TRIAL.search(line), _TREE.search(line), _COMMIT.search(line),
                   _VLM_DECLINED in line)
            if not any(hit):
                continue
            if cur is None:
                cur = {"frame": int(round(t * 20)) - 1, "lb": "not_offered", "lb_score": None,
                       "lb_feasible": None, "vlm_declined_all": False, "committed": None}
                out.append(cur)
            if hit[0]:
                cur["lb"] = "no_trajectory"
            if hit[1]:
                cur["lb"], cur["lb_score"] = ("verifier_pass" if hit[1].group(2) == "pass" else "verifier_fail"), float(hit[1].group(1))
            if hit[2]:
                cur["lb_feasible"] = f"{hit[2].group(2)}/{hit[2].group(3)}"
            if hit[3]:
                cur["committed"] = hit[3].group(1)
            if hit[4]:
                cur["vlm_declined_all"] = True
    return [q for q in out if q["committed"] is not None]


def _to_world(points, origin):
    x0, y0, yaw = origin
    right = np.array([-math.sin(yaw), math.cos(yaw)])
    fwd = np.array([math.cos(yaw), math.sin(yaw)])
    return np.array([x0, y0]) + points[:, :1] * right + points[:, 1:2] * fwd


def _lane_at(lane, ref, origin):
    """``lane`` built in the frame of pose ``ref``, moved into the frame of pose ``origin``."""
    from dataclasses import replace
    from relay.library.geometry import Polyline
    from relay.sim.trace import world_to_local

    if lane is None:
        return None
    pts = world_to_local(_to_world(np.asarray(lane.center.points), ref), origin)
    return replace(lane, center=Polyline(pts))


def analyse_run(job):
    row, _every, _library = job
    from relay.library.scene import Scene, Ego
    from relay.sim import scenes
    from relay.sim.cases import CARLA_PREFIX, run_of

    run = Path(row["run"])
    source = f"{CARLA_PREFIX}{row['_name']}/{run.name}"
    episode = row["episode"]
    gt = _ground_truth(run)
    dets = scenes.telemetry(episode, run_of(source))
    log = next((run / "logs").glob("*_shard0.log"))
    # lanes from the pose at the hand-over, while the ego still sat in its own lane; once stuck it
    # may stand across the centre line, and the map would then put the "route lane" elsewhere
    ref_det = scenes._record_at(dets, int(row["handover"]) - 1)
    ref = ref_det.pose
    lanes = scenes.town_map().lanes(ref, ref_det.z)
    out = []
    for q in carla_queries(log):
        if q["frame"] < int(row["handover"]) - 1:
            continue
        rec = gt.get(q["frame"] + 1)
        if rec is None:
            continue
        origin = scenes._record_at(dets, q["frame"]).pose
        route, left = _lane_at(lanes["route"], ref, origin), _lane_at(lanes["left"], ref, origin)
        if route is None:
            continue
        speed = _ego_speed(rec)
        objs = _gt_objects(rec, origin)
        truth = Scene(ego=Ego(speed), route_lane=route, left=left, objects=tuple(objs))
        s_ego, d_ego = route.center.project(np.array([0.0, 0.0]))
        span = truth.obstruction(route, s_ego, within_m=AHEAD_M)
        gap_s = None
        if span is not None and left is not None and left.drivable:
            lo, _ = left.center.project(np.array([0.0, 0.0]))
            hi = lo + (span.front_s - s_ego) + PAST_M
            moving = Scene(ego=truth.ego, route_lane=route, left=left,
                           objects=tuple(o for o in objs if not o.static))
            gap_s = moving.time_until_occupied(left, lo, hi, horizon_s=60.0)
        out.append({
            "episode": episode, "run": run.name, "frame": q["frame"], "speed_mps": round(speed, 2),
            "lateral_offset_m": round(float(d_ego), 2),
            "blocker_ahead_m": None if span is None else round(span.rear_s - s_ego, 1),
            "blocker_ids": [] if span is None else [o.id for o in span.objects],
            "left_lane": None if left is None else ("drivable/" + left.flow if left.drivable else "not_drivable"),
            "gap_s": None if gap_s is None else (round(gap_s, 1) if math.isfinite(gap_s) else "inf"),
            **{k: q[k] for k in ("lb", "lb_score", "lb_feasible", "vlm_declined_all", "committed")},
        })
    return out


def blame(r) -> str:
    """Who kept the bypass from being executed at a located decision."""
    if r["committed"] == "lane_bypass_left":
        return "executed"
    if r["lb"] == "no_trajectory":
        return "library_declined"
    if r["lb"] == "verifier_fail":
        return "verifier_rejected"
    if r["lb"] == "not_offered":
        return "not_offered"
    return "vlm_declined_all" if r["vlm_declined_all"] else "selection_chose_" + str(r["committed"])


def perceived_view(f):
    """What the stack saw at a located decision: the gap on the left lane by its perception, and the
    perceived movers that the ground truth says are standing still (within 3 m of a GT object slower
    than 0.5 m/s).  ``cause`` says whose failure the decision is: the library's only when the
    perceived scene also left the gap open."""
    from relay.library.scene import Scene
    from relay.sim import scenes
    from relay.sim.cases import CARLA_PREFIX, Case, run_of
    from relay.sim.runner import _world

    source = f"{CARLA_PREFIX}{f['_name']}/{f['run']}"
    case = Case(f["episode"], int(f["frame"]), "lane_bypass", {"side": "left"}, source, "stuck", True, True)
    sc = _world(case).perceived(0.0)
    gt = _gt_objects(_ground_truth(ARTIFACTS / "carla" / f["_name"] / f["run"])[int(f["frame"]) + 1],
                     scenes._record_at(scenes.telemetry(f["episode"], run_of(source)), int(f["frame"])).pose)
    phantoms = []
    for o in sc.objects:
        speed = math.hypot(o.vx, o.vy)
        if o.static or speed < MOVING_MPS or math.hypot(o.x, o.y) > 40.0:
            continue
        near = min(gt, key=lambda g: math.hypot(g.x - o.x, g.y - o.y), default=None)
        if near is not None and math.hypot(near.x - o.x, near.y - o.y) < 3.0 and math.hypot(near.vx, near.vy) < 0.5:
            phantoms.append({"id": o.id, "perceived_mps": round(speed, 1), "x_right_m": round(o.x, 1),
                             "y_forward_m": round(o.y, 1), "gt_id": near.id, "gt_kind": near.kind})
    gap = None
    route, left = sc.route_lane, sc.left
    s0, _ = route.center.project(np.zeros(2))
    span = sc.obstruction(route, s0, within_m=AHEAD_M)
    if span is not None and left is not None:
        lo, _ = left.center.project(np.zeros(2))
        hi = lo + (span.front_s - s0) + PAST_M
        movers = Scene(ego=sc.ego, route_lane=route, left=left, objects=tuple(o for o in sc.objects if not o.static))
        g = movers.time_until_occupied(left, lo, hi, horizon_s=60.0)
        gap = round(g, 1) if math.isfinite(g) else "inf"
    open_ = gap == "inf" or (gap is not None and gap >= GAP_S)
    cause = "library" if open_ else ("perception_phantom_mover" if phantoms else "perceived_traffic")
    return {"perceived_gap_s": gap, "phantom_movers": phantoms, "cause": cause}


def feasible(r) -> bool:
    gap = r["gap_s"]
    return (r["speed_mps"] < STOP_MPS and r["blocker_ahead_m"] is not None
            and (r["left_lane"] or "").startswith("drivable") and gap is not None
            and (gap == "inf" or gap >= GAP_S))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--episodes", default="", help="regex on the episode name")
    ap.add_argument("--arm", default="A")
    ap.add_argument("--library", default=str(LIBRARY_ROOT / "v0000"))
    ap.add_argument("--every", type=int, default=10, help="agent steps between samples (10 = 0.5 s)")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    out_dir = ARTIFACTS / "handover" / args.name
    rows = []
    for r in map(json.loads, open(out_dir / "results.jsonl")):
        moved = r.get("moved_last_10s_m")
        if (r["arm"] == args.arm and not r["success"] and not r.get("collisions") and moved is not None
                and moved < 5.0 and re.search(args.episodes, r["episode"])):
            rows.append({**r, "_name": args.name})
    print(f"{len(rows)} stuck runs", flush=True)
    frames = []
    with ProcessPoolExecutor(args.workers) as ex:
        for res in ex.map(analyse_run, [(r, args.every, args.library) for r in rows]):
            frames.extend(res)
            if res:
                print(f"  {res[0]['run']}: {len(res)} decisions, {sum(map(feasible, res))} located", flush=True)
    located = [f for f in frames if feasible(f)]
    with ProcessPoolExecutor(args.workers) as ex:
        for f, view in zip(located, ex.map(perceived_view, [{**f, "_name": args.name} for f in located])):
            f.update(view)
    with open(out_dir / "stuck_frames.jsonl", "w") as fh:
        fh.writelines(json.dumps(f) + "\n" for f in frames)
    summary = {}
    for run in sorted({f["run"] for f in frames}):
        fs = [f for f in frames if f["run"] == run]
        located = [f for f in fs if feasible(f)]
        summary[run] = {
            "episode": fs[0]["episode"], "decisions": len(fs),
            "stopped_blocked": sum(f["speed_mps"] < STOP_MPS and f["blocker_ahead_m"] is not None for f in fs),
            "located": len(located), "located_frames": [f["frame"] for f in located],
            "who_said_no": dict(collections.Counter(blame(f) for f in located)),
            "cause": dict(collections.Counter(f.get("cause") for f in located)),
            "left_lane": sorted({str(f["left_lane"]) for f in fs}),
            "max_gap_s_when_blocked": max([float("inf") if f["gap_s"] == "inf" else f["gap_s"]
                                           for f in fs if f["gap_s"] is not None] or [None], key=lambda v: -1 if v is None else v),
        }
    (out_dir / "stuck_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
