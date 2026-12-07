#!/usr/bin/env python3
"""Rebuild the scene of every committed maneuver of the evaluation and run the library on it in the proxy.

For each maneuver the harness committed in the CARLA evaluation (``relay.paths.EVAL_RUN``) with a primitive the
library defines (brake and wait excluded), the scene at its commit frame is rebuilt from the logs, and the
corresponding primitive of the given library version is rolled out with default arguments.  The table shows how much
of the evaluation the proxy can stage at all and what the library does there, per diagnosed cluster when a
diagnosis exists; it is a coverage report, not an evaluation.

    python tools/replay_failures.py [--library v0000] [--diagnosis DIR]   # -> <EVAL_RUN>/proxy_replay.{md,jsonl}
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relay.library import LibraryStore  # noqa: E402
from relay.paths import ARTIFACTS, EVAL_ID, EVAL_RUN, latest_diagnosis  # noqa: E402
from relay.sim.cases import eval_cases, world_of  # noqa: E402
from relay.sim.proxy_env import run  # noqa: E402
from relay.sim.vehicle import Vehicle  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", default=None, help="library version (default: the installed one)")
    ap.add_argument("--diagnosis", type=Path, default=None, help="relay.diagnose output (default: the newest)")
    args = ap.parse_args()
    lib = LibraryStore().load(args.library)
    vehicle = Vehicle.load(ARTIFACTS / "proxy")
    rows = []
    for case in eval_cases(EVAL_RUN, EVAL_ID, args.diagnosis or latest_diagnosis()):
        row = {"episode": case.episode, "frame": case.frame, "primitive": case.primitive, "category": case.category,
               **dict(case.values)}
        try:
            world = world_of(case)
            scene = world.perceived(0.0)
            ep = run(lib[case.primitive], world.perceived, dict(case.values), truth=world.truth, vehicle=vehicle,
                     speed=scene.ego.speed_mps, ranges=lib.range_of(case.primitive))
            row.update(outcome=ep.outcome, status=ep.status, reason=ep.reason, seconds=round(ep.duration, 2),
                       hit=ep.hit, start_contact=list(ep.start_contact), objects=len(world.tracks),
                       left=None if scene.left is None else scene.left.flow,
                       right=None if scene.right is None else scene.right.flow)
        except Exception as exc:                      # a scene or primitive that breaks is a result too
            row.update(outcome="error", status="error", reason=f"{type(exc).__name__}: {exc}")
        rows.append(row)

    out = EVAL_RUN
    with open(out / "proxy_replay.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    by = collections.defaultdict(collections.Counter)
    for r in rows:
        by[(r["category"], r["primitive"])][r["outcome"] if r["outcome"] != "stall" else f"stall:{r['status']}"] += 1
    cols = sorted({k for c in by.values() for k in c})
    lines = [f"# Proxy replay of {EVAL_ID} maneuvers (library {lib.path.name}, digest {lib.digest})", "",
             f"{len(rows)} maneuvers from {len({r['episode'] for r in rows})} routes; "
             f"{sum(bool(r.get('start_contact')) for r in rows)} start with the ego box already overlapping "
             f"a detected object.", "",
             "| cluster / route outcome | primitive | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for key in sorted(by):
        lines.append(f"| {key[0]} | {key[1]} | " + " | ".join(str(by[key].get(c, 0)) for c in cols) + " |")
    (out / "proxy_replay.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
