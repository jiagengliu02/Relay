#!/usr/bin/env python
"""Report of isolated primitive runs (tools/primitive_eval.py): per run, how the primitive ended,
when the first collision happened relative to the hand-over and which step of the primitive the
plan was in then, and the strict judgement.

A collision within AT_ANCHOR_S of the hand-over is marked ``anchor``: the world at the selection
moment already made it unavoidable for anything slower than an instant stop (0015: a 24 m/s
oncoming car 50 m off; 0080: contact 0.2 s in).

    python tools/iso_report.py iso_v0000 [iso_v0000_brake ...]
"""
from __future__ import annotations

import glob
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relay.paths import ARTIFACTS                                            # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from primitive_eval import primitive_end                                     # noqa: E402

AT_ANCHOR_S = 1.5
KINDS = ("collisions_vehicle", "collisions_layout", "collisions_pedestrian")


def collision_step(run: Path):
    """Agent step of the first collision: where the ego was closest to the logged contact point."""
    files = glob.glob(str(run / "res/*_res.json"))
    if not files:
        return None, None
    rec = json.load(open(files[0]))["_checkpoint"]["records"][0]["infractions"]
    texts = [t for k in KINDS for t in (rec.get(k) or [])]
    if not texts:
        return None, None
    m = re.search(r"x=([-\d.]+), y=([-\d.]+)", texts[0])
    obj = re.search(r"type=([\w.]+)", texts[0])
    if not m:
        return None, obj.group(1) if obj else None
    cx, cy = float(m.group(1)), float(m.group(2))
    logs = glob.glob(str(run / "episodes/*/scenarios/*/repro_log.jsonl"))
    if not logs:
        return None, obj.group(1) if obj else None
    oid = re.search(r"id=(\d+)", texts[0])
    oid = int(oid.group(1)) if oid else None
    best, best_d, ego_d = None, 1e9, None
    for line in open(logs[0]):
        r = json.loads(line)
        acts = {a[0]: a for a in r["actors"]}
        e = acts.get(r["ego_id"])
        if e is None:
            continue
        ed = math.hypot(e[2] - cx, e[3] - cy)
        o = acts.get(oid)
        # the moment of contact: the other actor nearest the contact point while the ego is near it too
        # (a car standing on the contact point for a minute otherwise dates the contact to its arrival)
        d = math.hypot(o[2] - cx, o[3] - cy) + ed if o is not None and o[1].startswith(("vehicle", "walker")) else ed
        if d < best_d - 1e-6:
            best, best_d = r["step"], d
    return best, obj.group(1) if obj else None


def step_at(run: Path, prim: str, t: float):
    """The step of the primitive's plan at game time t (from the relay trace)."""
    path = run / "relay_trace" / "primitives.jsonl"
    if not path.exists():
        return None
    last = None
    for line in open(path):
        r = json.loads(line)
        if not str(r.get("primitive", "")).startswith(prim + "@") or r.get("timestamp") is None:
            continue
        if float(r["timestamp"]) > t:
            break
        last = r
    if last is None:
        return None
    dt = t - float(last["timestamp"])
    seg = None
    for tr in last.get("transitions") or []:
        if len(tr) > 2 and float(tr[0]) <= dt + (last.get("transitions") or [[0]])[0][0]:
            seg = tr[2]
    return seg


def report(name: str) -> None:
    path = ARTIFACTS / "handover" / name / "results.jsonl"
    if not path.exists():
        print(f"== {name}: no results yet")
        return
    rows = [json.loads(l) for l in open(path)]
    counts = {}
    print(f"== {name}: {len(rows)} runs")
    for r in rows:
        if r.get("run"):
            r.update(primitive_end(Path(r["run"]), r["primitive"]))
        if r.get("error"):
            kind, extra = "error", r["error"][:60]
        elif r.get("strict") is None and not r.get("collisions"):
            kind, extra = "invalid", str(r.get("strict_why"))
        elif r.get("collisions"):
            st, obj = collision_step(Path(r["run"]))
            dt = None if st is None else (st - int(r["handover"])) * 0.05
            at = step_at(Path(r["run"]), r["primitive"], st * 0.05) if st is not None else None
            kind = "coll_anchor" if dt is not None and dt <= AT_ANCHOR_S else "collision"
            t_end = r.get("t_end")
            if kind == "collision" and st is not None and t_end is not None and st * 0.05 > float(t_end) + 2.0:
                kind = "coll_after"            # hit while standing after the primitive had ended
            extra = f"{obj} at +{dt:.1f} s, step {at}" if dt is not None else str(obj)
        else:
            kind, extra = ("ok" if r.get("strict") else "fail"), str(r.get("strict_why"))
        counts[kind] = counts.get(kind, 0) + 1
        ep = r["episode"].replace("Generalization_", "G_").replace("Base_", "")
        print(f"  {ep[:34]:34s} {r['primitive'][:18]:18s} r{r['repeat']} end={str(r.get('end'))[:14]:14s} "
              f"{kind:11s} {extra[:90]}")
    print("  totals:", counts)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        report(n)
