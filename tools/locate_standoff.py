"""Locate where hand-over runs went wrong by *mechanism*, from the CARLA ground truth.

The 12/17 re-check of custobs_r2 found that the stuck frames ``locate_stuck.py``
located were the aftermath of a standoff: the ego had stood half in the opposing
lane for 7-21 s with an oncoming car stopped nose to nose in front of it.  What
went wrong happened earlier, when the ego first stuck out into that lane while
the car came.  This tool finds that moment and the decisions around it.

For every run of ``--name`` (arm A by default; all outcomes, successes too, so
the two can be compared), every ``EVERY`` steps from the hand-over on:

* ``out_m``: how far the ego's body sticks out of the route lane towards the
  left lane (ground-truth position, route lane taken at the hand-over pose);
  ``intrudes`` when it sticks out more than ``OUT_M``;
* ``oncoming``: the nearest vehicle ahead in the left lane, its distance along
  the lane and speed (negative = coming towards the ego).  A *standing* vehicle
  counts as well: that is the car that stopped for the ego.

``onset``: the first step at which the ego intrudes while a vehicle in the left
lane is coming towards it within ``ONSET_M``; ``entry``: the step at which that
intrusion began; ``car_stopped``: when that car came to a stand.  Around the
onset (``entry - 2 s`` to ``car_stopped + 3 s``) it lists who drove the ego
(agent log controller: sparsedrivev2, recovery:<primitive>, recovery_hold:...;
steps before the hand-over are the replayed prefix) and every recovery decision
with how it ended (gen_failed / commit:<primitive> / unavailable:<reason>).

``mechanism`` per run:

* ``ok`` -- the run succeeded (with ``standoff`` noted if one formed and was resolved);
* ``standoff_collision`` -- collided with a vehicle while sticking out into the left lane
  (or within 2 s of it);
* ``standoff_stalemate`` -- stuck at the end, sticking out, a vehicle standing in the left
  lane ahead within ``STALE_M``;
* ``prop_collision`` -- collided with a static prop;
* ``blocked_in_lane`` -- stuck at the end inside the route lane with a prop ahead;
* ``vehicle_collision`` / ``stuck_other`` -- the rest.

``who`` for a failed standoff says who had the ego at the onset:

* ``harness_error`` -- most decisions in the window ended in gen_failed;
* ``planner`` -- SparseDrive drove the ego into the lane and no recovery decision in the
  window got an answer from the library;
* ``library`` -- recovery decisions in the window were answered by the library (commit or
  unavailable), so the library had the chance to give the lane back.

Written to ``artifacts/handover/<name>/standoff.jsonl`` (one row per run, with the sampled
track) and a summary on stdout.

    python tools/locate_standoff.py --name custobs_clean --episodes '^Base_CustomObstacles_'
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from relay.paths import ARTIFACTS                       # noqa: E402

EVERY = 5
OUT_M = 0.3            # body this far past the route lane's edge counts as sticking out
ONSET_M = 40.0
STALE_M = 20.0
HALF_W = 1.0           # half the ego's width
STAND_MPS = 0.5


def _local(xy, pose):
    from relay.sim.trace import world_to_local

    (lx, ly), = world_to_local(np.array([xy], dtype=float), pose)
    return float(lx), float(ly)


def analyse(row, name, arm_dir=None):
    from build_review import controllers, decisions, parse_log, repro
    from locate_collisions import _infraction
    from relay.sim import scenes
    from relay.sim.cases import CARLA_PREFIX, run_of
    from relay.sim.trace import world_to_local

    run = Path(row["run"])
    ho = int(row["handover"])
    source = f"{CARLA_PREFIX}{name}/{run.name}"
    dets = scenes.telemetry(row["episode"], run_of(source))
    ref = scenes._record_at(dets, ho - 1)
    lanes = scenes.town_map().lanes(ref.pose, ref.z)
    route, left = lanes["route"], lanes["left"]
    out = {"episode": row["episode"], "run": run.name, "arm": row["arm"], "handover": ho,
           "success": bool(row["success"]), "collision": bool(row.get("collisions")),
           "left_lane": None if left is None else ("drivable/" + left.flow if left.drivable else "not_drivable")}
    gt = repro(run)
    if route is None:
        out["mechanism"] = "no_route_lane"
        return out
    # +1 towards the left lane
    sgn = 1.0
    if left is not None:
        _s, dl = route.center.project(np.asarray(left.center.points)[len(left.center.points) // 2])
        sgn = 1.0 if dl > 0 else -1.0
    half = 0.5 * route.width_m

    track = []
    for step in sorted(s for s in gt if s >= ho - 1 and s % EVERY == 0):
        rec = gt[step]
        ego = next(a for a in rec["actors"] if a[0] == rec["ego_id"])
        ex, ey = _local((ego[2], ego[3]), ref.pose)
        s_e, d_e = route.center.project(np.array([ex, ey]))
        out_m = sgn * float(d_e) + HALF_W - half
        t = route.center.tangent(s_e)
        onc = None
        if left is not None:
            s_l, _ = left.center.project(np.array([ex, ey]))
            for a in rec["actors"]:
                if a[0] == rec["ego_id"] or not str(a[1]).startswith("vehicle."):
                    continue
                ax, ay = _local((a[2], a[3]), ref.pose)
                s_a, d_a = left.center.project(np.array([ax, ay]))
                if abs(d_a) > 0.5 * left.width_m or not 0.0 < s_a - s_l < 80.0:
                    continue
                (vx, vy), = world_to_local(np.array([[a[8], a[9]]]), (0.0, 0.0, ref.pose[2]))
                v_along = float(vx * t[0] + vy * t[1])
                if onc is None or s_a - s_l < onc[1]:
                    onc = (str(a[0]), round(float(s_a - s_l), 1), round(v_along, 1))
        track.append([step, round(out_m, 2), round(math.hypot(ego[8], ego[9]), 2), onc])
    out["max_out_m"] = max((x[1] for x in track), default=None)

    onset = next((x for x in track if x[1] > OUT_M and x[3] and x[3][1] <= ONSET_M and x[3][2] < -1.0), None)
    events = parse_log(next((run / "logs").glob("*_shard0.log")))
    decs = decisions(events, ho)
    ctl = controllers(next((run / "logs").glob("*_shard0.log")))
    if onset:
        i = track.index(onset)
        j = i
        while j > 0 and track[j - 1][1] > OUT_M:
            j -= 1
        entry = track[j][0]
        car = onset[3][0]
        stopped = next((x[0] for x in track[i:] if x[3] and x[3][0] == car and abs(x[3][2]) < STAND_MPS), None)
        lo, hi = entry - 40, (stopped or onset[0]) + 60
        moving = collections.Counter(("replayed_prefix" if c[0] < ho else c[1].split(":")[0] + ":" + c[1].split(":")[1]
                                      if ":" in c[1] else c[1]) for c in ctl if lo <= c[0] <= hi and c[2] > 0.5)
        entering = collections.Counter(("replayed_prefix" if c[0] < ho else c[1].split(":")[0])
                                       for c in ctl if entry - 40 <= c[0] <= entry + 20 and c[2] > 0.5)
        win = [d for d in decs if lo <= d["f"] <= hi]
        out["standoff"] = {"entry": entry, "onset": onset[0], "car": car, "car_dist_m": onset[3][1],
                           "car_mps": -onset[3][2], "car_stopped": stopped, "ego_mps_at_onset": onset[2],
                           "out_m_at_onset": onset[1], "moving_by": dict(moving), "entering_by": dict(entering),
                           "decisions": [[d["f"], d["end"]] for d in win]}
    # mechanism
    tail = [x for x in track if x[0] >= track[-1][0] - 200] if track else []
    end = track[-1] if track else None
    kind, (otype, oid) = _infraction(run) if row.get("collisions") else (None, (None, None))
    if row["success"]:
        mech = "ok"
    elif kind == "collisions_layout":
        mech = "prop_collision"
    elif kind:
        contact = None
        for step in sorted(s for s in gt if s >= ho):
            rec = gt[step]
            e = next(a for a in rec["actors"] if a[0] == rec["ego_id"])
            o = next((a for a in rec["actors"] if a[0] == oid), None)
            if o is not None and math.hypot(e[2] - o[2], e[3] - o[3]) - 4.6 < 1.0:
                contact = step
                break
        near = [x for x in track if contact is not None and contact - 40 <= x[0] <= contact]
        mech = "standoff_collision" if any(x[1] > OUT_M for x in near) else "vehicle_collision"
        out["contact"] = contact
        out["other"] = otype
    elif end and end[1] > OUT_M and any(x[3] and x[3][1] <= STALE_M and abs(x[3][2]) < STAND_MPS for x in tail):
        mech = "standoff_stalemate"
    elif end and end[1] <= OUT_M:
        mech = "blocked_in_lane"
    else:
        mech = "stuck_other"
    out["mechanism"] = mech
    so = out.get("standoff")
    if so and mech.startswith("standoff"):
        ends = [d[1] for d in so["decisions"]]
        gf = sum(e == "gen_failed" for e in ends)
        answered = [e for e in ends if e != "gen_failed"]
        if ends and gf > len(ends) / 2:
            who = "harness_error"
        elif not answered:
            who = "planner"
        else:
            who = "library"
        out["who"] = who
    out["track"] = track
    return out


def _job(args):
    row, name = args
    try:
        return analyse(row, name)
    except Exception as exc:                  # one broken run must not stop the rest
        return {"episode": row["episode"], "run": Path(row["run"]).name, "arm": row["arm"], "error": repr(exc)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--episodes", default="")
    ap.add_argument("--arm", default="A", help="A, B or AB")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="standoff.jsonl")
    args = ap.parse_args()
    out_dir = ARTIFACTS / "handover" / args.name
    rows = [r for r in map(json.loads, open(out_dir / "results.jsonl"))
            if r["arm"] in args.arm and re.search(args.episodes, r["episode"]) and r.get("steps")]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(_job, [(r, args.name) for r in rows]))
    with open(out_dir / args.out, "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in res)
    for arm in sorted({r["arm"] for r in res}):
        rs = [r for r in res if r["arm"] == arm]
        print(f"arm {arm}: {len(rs)} runs")
        print("  mechanism:", dict(collections.Counter(r.get("mechanism", "error") for r in rs)))
        print("  who (failed standoffs):", dict(collections.Counter(r["who"] for r in rs if r.get("who"))))
        print("  runs with a standoff onset:", sum(1 for r in rs if r.get("standoff")),
              "| resolved (ok):", sum(1 for r in rs if r.get("standoff") and r.get("mechanism") == "ok"))
        errs = [r for r in rs if r.get("error")]
        if errs:
            print("  errors:", len(errs), errs[0]["error"][:200])


if __name__ == "__main__":
    main()
