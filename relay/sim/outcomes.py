"""Route outcomes of a CARLA evaluation run (scores, infractions, a coarse category), for either run layout.

Success: status Completed/Perfect and no infraction other than min_speed_infractions / outside_route_lanes.
This is the leaderboard's view only; what actually happened in an episode, and why, comes from
``relay.diagnose`` (the leaderboard misses contacts and standoffs).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

from relay.paths import EVAL_RUN
from relay.sim import layout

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
        return "timeout"                                     # the simulation cap ended the route
    return "other"


def _result_files(run: Path) -> Iterator[Tuple[str, Path]]:
    """(route id, checkpoint) per scored episode, sorted by id, for either layout."""
    if (run / "res").is_dir():                                   # legacy
        for path in sorted((run / "res").glob("[0-9][0-9][0-9][0-9]_res.json")):
            yield path.name[:4], path
        return
    for ep in sorted(layout.episodes(run), key=lambda e: e.id):  # v2: episodes/<name>/result.json
        if ep.result.exists():
            yield ep.id, ep.result


def load_outcomes(run: Path = EVAL_RUN) -> List[RouteOutcome]:
    run = Path(run)
    names = _episode_names(run)
    out: List[RouteOutcome] = []
    for rid, path in _result_files(run):
        recs = json.loads(path.read_text())["_checkpoint"]["records"]
        if not recs:
            continue                                             # never started (e.g. a CARLA crash at load)
        r = recs[-1]
        inf = {k: list(v) for k, v in r["infractions"].items() if v}
        success = r["status"] in ("Completed", "Perfect") and not (set(inf) - IGNORED_INFRACTIONS)
        episode = names.get(rid, "")
        split, scen = (episode.split("_")[0], episode.split("_")[1]) if episode else ("", "")
        collisions = []
        for kind in ("collisions_pedestrian", "collisions_vehicle", "collisions_layout"):
            for msg in inf.get(kind, []):
                m = _LOC.search(msg)
                if m:
                    collisions.append({"kind": kind, "other": m.group(1),
                                       "ego_xyz": [float(m.group(2)), float(m.group(3)), float(m.group(4))]})
        out.append(RouteOutcome(route_id=rid, episode=episode, scenario_type=scen, split=split, status=r["status"],
                                success=success, driving_score=float(r["scores"]["score_composed"]),
                                route_completion=float(r["scores"]["score_route"]),
                                duration_game=float(r.get("meta", {}).get("duration_game", float("nan"))),
                                infractions=inf, category=_category(r["status"], inf, success),
                                collisions=collisions))
    return out
