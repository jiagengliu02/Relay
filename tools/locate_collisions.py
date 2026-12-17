"""Locate the collisions of hand-over runs, from the CARLA ground truth.

For every run of ``--name`` that ended in a collision (arm A by default):

* the other actor: id and type, from the leaderboard infraction record;
* contact: the first step after the hand-over at which the ego and that actor
  come within ``CONTACT_M`` (centre distance, minus half lengths; a coarse box test);
* at contact: the ego's speed, the other actor's speed, and whether the other
  actor was closing on a (nearly) stopped ego -- ``ego_stopped`` means the ego
  moved slower than ``STOP_MPS``, so the contact was not the ego's motion;
* perceived: whether the stack's perception had an object within ``SEEN_M`` of
  the other actor in the frame before contact;
* maneuver: the primitive committed last before contact (agent log).

``responsible`` is ``ego_motion`` when the ego was moving into the contact and
``other_actor`` when a stopped ego was hit.  Written to
``artifacts/handover/<name>/collision_frames.jsonl``.

    python tools/locate_collisions.py --name custobs_r2 --episodes '^Base_CustomObstacles_'
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from relay.paths import ARTIFACTS                       # noqa: E402

CONTACT_M = 1.0
STOP_MPS = 0.3
SEEN_M = 3.0
_INFRACTION = re.compile(r"type=([\w.]+) and id=(\d+)")


def _infraction(run: Path):
    for f in (run / "res").glob("*_res.json"):
        rec = json.load(open(f))["_checkpoint"]["records"][0]["infractions"]
        for key in ("collisions_vehicle", "collisions_pedestrian", "collisions_layout"):
            for txt in rec.get(key, []):
                m = _INFRACTION.search(txt)
                return key, (m.group(1), int(m.group(2))) if m else (None, None)
    return None, (None, None)


def _actor(rec, actor_id):
    return next((a for a in rec["actors"] if a[0] == actor_id), None)


def analyse(row, name):
    from locate_stuck import carla_queries, _ground_truth
    from relay.sim import scenes
    from relay.sim.cases import CARLA_PREFIX, run_of
    from relay.sim.trace import world_to_local

    run = Path(row["run"])
    kind, (otype, oid) = _infraction(run)
    out = {"episode": row["episode"], "run": run.name, "kind": kind, "other_type": otype, "other_id": oid}
    if oid is None:
        return out
    gt = _ground_truth(run)
    steps = sorted(s for s in gt if s >= int(row["handover"]))
    contact = None
    for s in steps:
        rec = gt[s]
        ego, other = _actor(rec, rec["ego_id"]), _actor(rec, oid)
        if ego is None or other is None:
            continue
        if math.hypot(ego[2] - other[2], ego[3] - other[3]) - 4.6 < CONTACT_M:
            contact = s
            break
    if contact is None:
        out["contact"] = None
        return out
    rec = gt[contact]
    ego, other = _actor(rec, rec["ego_id"]), _actor(rec, oid)
    ev, ov = math.hypot(ego[8], ego[9]), math.hypot(other[8], other[9])
    frame = contact - 1
    source = f"{CARLA_PREFIX}{name}/{run.name}"
    dets = scenes.telemetry(row["episode"], run_of(source))
    prev = scenes._record_at(dets, frame - 1)
    pose = prev.pose
    (lx, ly), = world_to_local(np.array([[other[2], other[3]]]), pose)
    seen = [o for o in scenes._objects(prev, pose) if math.hypot(o.x - lx, o.y - ly) < SEEN_M]
    log = next((run / "logs").glob("*_shard0.log"))
    committed = [q for q in carla_queries(log) if q["frame"] <= frame]
    out.update({
        "contact_frame": frame, "ego_speed_mps": round(ev, 2), "other_speed_mps": round(ov, 2),
        "ego_stopped": ev < STOP_MPS, "other_local": [round(lx, 1), round(ly, 1)],
        "perceived": bool(seen), "perceived_mps": [round(math.hypot(o.vx, o.vy), 1) for o in seen],
        "maneuver": committed[-1]["committed"] if committed else None,
        "maneuver_frame": committed[-1]["frame"] if committed else None,
        "responsible": "other_actor" if ev < STOP_MPS else "ego_motion",
    })
    # where the ego stood: offset from the hand-over route lane, and when it first stuck out of it
    from locate_stuck import _lane_at

    ref_det = scenes._record_at(dets, int(row["handover"]) - 1)
    route = scenes.town_map().lanes(ref_det.pose, ref_det.z)["route"]
    queries = carla_queries(log)

    def offset(f):
        origin = scenes._record_at(dets, f).pose
        return float(_lane_at(route, ref_det.pose, origin).center.project(np.zeros(2))[1])

    half = 0.5 * route.width_m
    out["ego_offset_at_contact_m"] = round(offset(frame), 2)
    out["ego_out_of_lane_at_contact"] = abs(out["ego_offset_at_contact_m"]) + 1.0 > half
    left_at = next((f for f in range(int(row["handover"]) - 1, frame + 1, 5) if abs(offset(f)) + 1.0 > half), None)
    out["left_lane_frame"] = left_at
    if left_at is not None:
        before = [q for q in queries if q["frame"] <= left_at]
        out["maneuver_when_left_lane"] = before[-1]["committed"] if before else "(replayed prefix or warm-up)"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--episodes", default="")
    ap.add_argument("--arm", default="A")
    args = ap.parse_args()
    out_dir = ARTIFACTS / "handover" / args.name
    rows = [r for r in map(json.loads, open(out_dir / "results.jsonl"))
            if r["arm"] == args.arm and r.get("collisions") and re.search(args.episodes, r["episode"])]
    res = [analyse(r, args.name) for r in rows]
    with open(out_dir / "collision_frames.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in res)
    for r in res:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
