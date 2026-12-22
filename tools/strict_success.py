"""Stricter success for hand-over runs: the ego got past the props that blocked it.

``handover_eval`` counts a run as a success when it did not collide and either
completed the route or moved >= 5 m in its last 10 s.  In a standoff the ego can
drive 9 m into the opposing lane in the last 10 s and stop nose to nose with an
oncoming car: that counted as a success (custobs_c10p 0020 r1, 12/17).

Here, from the ground-truth repro log: the static props ahead of the ego at the
hand-over step (0-40 m ahead, within 3 m sideways, in the hand-over frame) must
all be behind the ego's rear bumper at the end, and the ego must be back within
``BACK_M`` of its hand-over lateral offset (inside its lane, not stopped half in
the other one; not checked once the ego is FAR_PAST_M beyond the last prop, where
the hand-over frame's sideways offset means little on a curve).  With no props
ahead the original criterion stands.  A run that ended within MIN_STEPS of the
hand-over without completing the route (wall-clock time-out) is invalid ("----").

Usage: python3 tools/strict_success.py NAME [NAME ...]   (writes nothing, prints a table)
"""
import glob
import json
import math
import sys
from pathlib import Path

AHEAD_M, SIDE_M, BACK_M, REAR_M, FAR_PAST_M, MIN_STEPS = 40.0, 3.0, 1.2, 2.5, 15.0, 200


def judge(row):
    if row.get("status") in (None, "no result") or not row.get("steps"):
        return None, f"invalid: no result ({row.get('status')})"
    run = Path(row["run"])
    logs = glob.glob(str(run / "episodes/*/scenarios/*/repro_log.jsonl"))
    if not logs or row.get("collisions"):
        return row.get("success", False), "collision" if row.get("collisions") else "no log"
    if (row.get("steps") or 0) < row["handover"] + MIN_STEPS and (row.get("route_completion") or 0) < 99.0:
        return None, f"invalid: ended {row.get('steps')} steps, hand-over at {row['handover']} ({row.get('status')})"
    if (row.get("route_completion") or 0) >= 99.0:
        return True, "route completed"
    recs = [json.loads(l) for l in open(logs[0])]
    h = next((r for r in recs if r["step"] >= row["handover"]), None)
    if h is None:
        return row.get("success", False), "no handover step"
    ego = lambda r: next(a for a in r["actors"] if a[0] == r["ego_id"])
    e0 = ego(h)
    yaw = math.radians(e0[6])
    c, s = math.cos(yaw), math.sin(yaw)
    frame = lambda x, y: ((x - e0[2]) * c + (y - e0[3]) * s, -(x - e0[2]) * s + (y - e0[3]) * c)
    props = [frame(a[2], a[3]) for a in h["actors"] if str(a[1]).startswith("static.")]
    props = [(f, l) for f, l in props if 0.0 < f <= AHEAD_M and abs(l) <= SIDE_M]
    if not props:
        return row.get("success", False), "no props ahead"
    f1, l1 = frame(*ego(recs[-1])[2:4])
    far = max(f for f, _ in props)
    past = f1 - REAR_M > far
    back = abs(l1) <= BACK_M or f1 > far + FAR_PAST_M     # far on, the hand-over frame's sideways means little
    return past and back, f"ego {f1:.1f} m on, {l1:+.1f} m side; last prop at {far:.1f} m"


def main():
    for name in sys.argv[1:]:
        p = Path("artifacts/handover") / name / "results.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in open(p)]
        flips = 0
        print(f"== {name}")
        for r in rows:
            if "run" not in r or "handover" not in r:
                continue
            ok, why = judge(r)
            mark = "" if ok == bool(r.get("success")) else "  <-- was " + ("ok" if r.get("success") else "fail")
            if ok is None:
                print(f"  {r['episode'][-26:]} {r['arm']} r{r['repeat']}: ---- {why}{mark}")
                flips += 1
                continue
            flips += bool(mark)
            print(f"  {r['episode'][-26:]} {r['arm']} r{r['repeat']}: {'OK  ' if ok else 'FAIL'} {why}{mark}")
        print(f"  flipped: {flips}/{len(rows)}")


if __name__ == "__main__":
    main()
