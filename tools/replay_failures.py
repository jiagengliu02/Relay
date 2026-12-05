#!/usr/bin/env python3
"""Rebuild the scene of every maneuver in the E_0 failures and run the library on it in the proxy.

For each recovery segment of a failed route (brake and wait excluded) the scene
at its commit frame is rebuilt from the logs, and the corresponding primitive
of the given library version is rolled out with default arguments.  The table
shows how much of E_0's failures the proxy can stage at all and what the
library does there; it is a coverage report, not an evaluation.

    python tools/replay_failures.py [--library v0000]   # -> artifacts/e0/proxy_replay.{md,jsonl}
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relay.library import LibraryStore  # noqa: E402
from relay.paths import ARTIFACTS  # noqa: E402
from relay.sim.proxy_env import run  # noqa: E402
from relay.sim.scenes import logged_world  # noqa: E402
from relay.sim.vehicle import Vehicle  # noqa: E402

SIDED = {"lane_bypass": "lane_bypass", "lane": "lane_change", "swerve": "swerve", "back": "back",
         "back_bypass": "back_bypass"}


def new_name(old: str):
    """E_0 primitive name -> (library primitive, arguments)."""
    for side in ("left", "right"):
        if old.endswith("_" + side):
            stem = old[: -len(side) - 1]
            return SIDED.get(stem), {"side": side}
    return (old if old in ("creep", "creep_back", "three_point") else None), {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--library", default=None, help="library version (default: the installed one)")
    args = ap.parse_args()
    lib = LibraryStore().load(args.library)
    vehicle = Vehicle.load(ARTIFACTS / "proxy")
    failures = [json.loads(line) for line in open(ARTIFACTS / "e0" / "failures.jsonl")]
    rows = []
    for f in failures:
        for seg in f["segments"]:
            name, values = new_name(seg["primitive"])
            if name is None:
                continue
            row = {"episode": f["episode"], "category": f["category"], "frame": seg["commit_frame"],
                   "e0_primitive": seg["primitive"], "e0_aborted": seg["aborted"], "primitive": name, **values}
            try:
                world = logged_world(f["episode"], seg["commit_frame"])
                scene = world.perceived(0.0)
                ep = run(lib[name], world.perceived, values, truth=world.truth, vehicle=vehicle,
                         speed=scene.ego.speed_mps, ranges=lib.range_of(name))
                row.update(outcome=ep.outcome, status=ep.status, reason=ep.reason, seconds=round(ep.duration, 2),
                           hit=ep.hit, start_contact=list(ep.start_contact), objects=len(world.tracks),
                           left=None if scene.left is None else scene.left.flow,
                           right=None if scene.right is None else scene.right.flow)
            except Exception as exc:                      # a scene or primitive that breaks is a result too
                row.update(outcome="error", status="error", reason=f"{type(exc).__name__}: {exc}")
            rows.append(row)

    out = ARTIFACTS / "e0"
    with open(out / "proxy_replay.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    by = collections.defaultdict(collections.Counter)
    for r in rows:
        by[r["primitive"]][r["outcome"] if r["outcome"] != "stall" else f"stall:{r['status']}"] += 1
    cols = sorted({k for c in by.values() for k in c})
    lines = [f"# Proxy replay of E_0 failure maneuvers (library {lib.path.name}, digest {lib.digest})", "",
             f"{len(rows)} maneuvers from {len({r['episode'] for r in rows})} failed routes; "
             f"{sum(bool(r.get('start_contact')) for r in rows)} start with the ego box already overlapping "
             f"a detected object.", "",
             "| primitive | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name in sorted(by):
        lines.append(f"| {name} | " + " | ".join(str(by[name].get(c, 0)) for c in cols) + " |")
    (out / "proxy_replay.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
