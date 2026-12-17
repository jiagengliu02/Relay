"""Index the E_0 run: route outcomes, failures and their recovery segments.

Success follows the paper-experiment audit (output/paper_experiments/说明.txt):
status Completed/Perfect and no infraction other than min_speed_infractions /
outside_route_lanes.  On 0923 + stop512 replacements this gives 170 / 200.

    python -m relay.e0.index            # writes artifacts/e0/{routes,failures,segments}.jsonl, summary.md
    python -m relay.e0.index --source carla:<run dir name>    # any other run, into artifacts/sources/<source>/

``segments.jsonl`` describes every route (succeeded or not) with its recovery
segments; it is what :func:`relay.sim.cases.run_cases` reads.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from relay.paths import ARTIFACTS, E0_RUN
from relay.sim.trace import load_episode
from relay.sim.segments import recovery_segments

IGNORED_INFRACTIONS = {"min_speed_infractions", "outside_route_lanes"}
_LOC = re.compile(r"type=([\w.\-]+).*?at \(x=([-\d.]+), y=([-\d.]+), z=([-\d.]+)\)")


@dataclass
class RouteOutcome:
    route_id: str                  # 4-digit id, e.g. "0021"
    episode: str                   # e.g. Base_CustomObstacles_0021
    scenario_type: str             # e.g. CustomObstacles
    split: str                     # Base | Generalization
    status: str
    success: bool
    driving_score: float
    route_completion: float
    duration_game: float
    infractions: Dict[str, List[str]]
    category: str                  # success | collision_<kind> | timeout | blocked | other
    collisions: List[Dict[str, object]] = field(default_factory=list)


def _episode_names(run: Path) -> Dict[str, str]:
    names = json.loads((run / "episodes_requested.json").read_text())["episodes"]
    return {n.rsplit("_", 1)[-1]: n for n in names}


def _category(status: str, inf: Dict[str, List[str]], success: bool) -> str:
    if success:
        return "success"
    for kind in ("collisions_pedestrian", "collisions_vehicle", "collisions_layout"):
        if inf.get(kind):
            return "collision_" + kind.split("_", 1)[1]
    if inf.get("vehicle_blocked"):
        return "blocked"
    if inf.get("route_timeout") or status == "Failed":
        # 180 s simulation cap: the route was not finished in time
        return "timeout"
    return "other"


def load_outcomes(run: Path = E0_RUN) -> List[RouteOutcome]:
    names = _episode_names(run)
    out: List[RouteOutcome] = []
    for path in sorted((run / "res").glob("[0-9][0-9][0-9][0-9]_res.json")):
        rid = path.name[:4]
        recs = json.loads(path.read_text())["_checkpoint"]["records"]
        if not recs:
            continue
        r = recs[-1]
        inf = {k: list(v) for k, v in r["infractions"].items() if v}
        bad = set(inf) - IGNORED_INFRACTIONS
        success = r["status"] in ("Completed", "Perfect") and not bad
        episode = names.get(rid, "")
        split, scen = (episode.split("_")[0], episode.split("_")[1]) if episode else ("", "")
        collisions = []
        for kind in ("collisions_pedestrian", "collisions_vehicle", "collisions_layout"):
            for msg in inf.get(kind, []):
                m = _LOC.search(msg)
                if m:
                    collisions.append(
                        {"kind": kind, "other": m.group(1),
                         "ego_xyz": [float(m.group(2)), float(m.group(3)), float(m.group(4))]}
                    )
        out.append(
            RouteOutcome(
                route_id=rid,
                episode=episode,
                scenario_type=scen,
                split=split,
                status=r["status"],
                success=success,
                driving_score=float(r["scores"]["score_composed"]),
                route_completion=float(r["scores"]["score_route"]),
                duration_game=float(r["meta"].get("duration_game", float("nan"))),
                infractions=inf,
                category=_category(r["status"], inf, success),
                collisions=collisions,
            )
        )
    return out


def _collision_frames(trace, collisions: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Time-align each collision: the frame whose ego position is nearest the contact point."""
    out = []
    if len(trace.pose_frame) == 0:
        return out
    xy = trace.pose_xyyaw[:, :2]
    for c in collisions:
        p = np.asarray(c["ego_xyz"][:2])
        d = np.linalg.norm(xy - p, axis=1)
        k = int(np.argmin(d))
        frame = int(trace.pose_frame[k])
        idx = int(np.clip(np.searchsorted(trace.frame, frame), 0, len(trace.frame) - 1))
        out.append({**c, "frame": frame, "match_dist_m": float(d[k]),
                    "source_at_contact": trace.source[idx]})
    return out


def describe_failure(outcome: RouteOutcome, run: Path = E0_RUN) -> Dict[str, object]:
    trace = load_episode(run / "episodes" / outcome.episode)
    segs = recovery_segments(trace)
    sources = Counter(s.split(":", 1)[0] for s in trace.source)
    moving = [s for s in segs if s.planned_duration_sec > 0]
    return {
        **outcome.__dict__,
        "frames": int(len(trace.frame)),
        "source_share": {k: round(v / max(len(trace.source), 1), 4) for k, v in sources.items()},
        "collisions": _collision_frames(trace, outcome.collisions),
        "segments": [s.to_dict() for s in segs],
        "moving_segments": len(moving),
        "aborted_moving_segments": sum(s.aborted for s in moving),
        "primitives_used": dict(Counter(s.primitive for s in segs)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default=None, help="case source, e.g. carla:<run dir name> (default: E_0)")
    ap.add_argument("--run", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    from relay.sim.cases import E0_SOURCE, index_dir, run_of

    source = args.source or E0_SOURCE
    args.run = args.run or run_of(source)
    args.out = args.out or index_dir(source)
    args.out.mkdir(parents=True, exist_ok=True)

    outcomes = load_outcomes(args.run)
    with open(args.out / "routes.jsonl", "w") as fh:
        for o in outcomes:
            fh.write(json.dumps(o.__dict__) + "\n")
    with open(args.out / "segments.jsonl", "w") as fh:
        for o in outcomes:
            try:
                d = describe_failure(o, args.run)
            except (OSError, ValueError, KeyError, IndexError) as exc:
                print(f"{o.route_id} skipped: {type(exc).__name__}: {exc}", flush=True)
                continue
            fh.write(json.dumps(d) + "\n")
    failures = [o for o in outcomes if not o.success]
    described = []
    with open(args.out / "failures.jsonl", "w") as fh:
        for o in failures:
            d = describe_failure(o, args.run)
            described.append(d)
            fh.write(json.dumps(d) + "\n")
            print(f"{o.route_id} {o.category:22s} segs={len(d['segments']):3d} "
                  f"aborted={d['aborted_moving_segments']}", flush=True)

    lines = [
        f"# E_0 failures ({args.run.name})", "",
        f"{sum(o.success for o in outcomes)} / {len(outcomes)} routes succeed; "
        f"{len(failures)} failures.", "",
        "| route | episode | category | DS | RC | contact source | moving segs | aborted | primitives |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for d in described:
        contact = ", ".join(sorted({c["source_at_contact"] for c in d["collisions"]})) or "-"
        prims = ", ".join(f"{k}x{v}" for k, v in sorted(d["primitives_used"].items()))
        lines.append(
            f"| {d['route_id']} | {d['episode']} | {d['category']} | {d['driving_score']:.1f} | "
            f"{d['route_completion']:.1f} | {contact} | {d['moving_segments']} | "
            f"{d['aborted_moving_segments']} | {prims} |"
        )
    lines += ["", "Category counts: " + json.dumps(Counter(d["category"] for d in described))]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
