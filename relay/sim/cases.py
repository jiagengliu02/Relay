"""Cases: the unit a library is rehearsed on in the proxy.

A case is one maneuver of a logged run: the scene at the frame where the
harness committed to a primitive, and the primitive (with its categorical
arguments, such as the side) that was chosen there.  Rolling the current
library out on a case answers "what would this library do at that moment";
a case whose rollout ends in a collision, off the road or in a timeout is a
failure for the investigation loop.

The cases of E_0 come from ``artifacts/e0/failures.jsonl`` (the maneuvers of
the 30 failed routes of the formal 0923 run).  The primitive names of that run
map onto the rewritten library through :func:`library_name`.

A case can also come from any other CARLA run with the same layout (for
example a baseline of a library version run through the bridge): its source is
``carla:<run directory name under artifacts/carla>`` (:func:`run_of`), and
:func:`run_cases` reads the index :mod:`relay.e0.index` wrote for it.  Such an
index covers every route, so maneuvers of routes that succeeded are cases too
(regression cases), and a maneuver that was running when, or just before, the
route's real collision happened is marked ``implicated``: those are the
failures CARLA attributes to a primitive.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from relay.paths import ARTIFACTS, E0_RUN

E0_SOURCE = "e0-0923"
_SIDED = {"lane_bypass": "lane_bypass", "lane": "lane_change", "swerve": "swerve", "back": "back",
          "back_bypass": "back_bypass"}
_PLAIN = ("creep", "creep_back", "three_point", "brake", "wait")
CARLA_PREFIX = "carla:"
IMPLICATED_AFTER_FRAMES = 20                     # a collision up to 1 s after a maneuver ended still counts


def library_name(old: str) -> Tuple[Optional[str], Dict[str, Any]]:
    """E_0 primitive name -> (library primitive, categorical arguments); ``(None, {})`` if there is none."""
    for side in ("left", "right"):
        if old.endswith("_" + side):
            return _SIDED.get(old[: -len(side) - 1]), {"side": side}
    return (old if old in _PLAIN else None), {}


@dataclass(frozen=True)
class Case:
    episode: str
    frame: int                                   # commit frame of the maneuver
    primitive: str                               # library primitive
    values: Mapping[str, Any] = field(default_factory=dict)   # categorical arguments fixed by the log
    source: str = E0_SOURCE
    category: str = ""                           # how the logged route ended (for reports only)
    implicated: bool = False                     # the route's real collision happened during (or just after) it
    must_progress: bool = False                  # the route got stuck here: declining (abort, not applicable) fails too

    @property
    def id(self) -> str:
        tail = "".join(f",{k}={v}" for k, v in sorted(self.values.items()))
        return f"{self.source}/{self.episode}@{self.frame}:{self.primitive}{tail}" + ("!" if self.must_progress else "")

    def to_json(self) -> Dict[str, Any]:
        return {"episode": self.episode, "frame": self.frame, "primitive": self.primitive,
                "values": dict(self.values), "source": self.source, "category": self.category,
                "implicated": self.implicated, "must_progress": self.must_progress}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Case":
        return cls(**dict(data))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Case) and other.id == self.id

    def __hash__(self) -> int:
        return hash(self.id)


def e0_cases(path: Optional[Path] = None) -> List[Case]:
    """Every maneuver of the failed E_0 routes that the library has a primitive for."""
    path = Path(path or ARTIFACTS / "e0" / "failures.jsonl")
    out: List[Case] = []
    for line in open(path):
        f = json.loads(line)
        for seg in f["segments"]:
            name, values = library_name(seg["primitive"])
            if name is not None:
                out.append(Case(f["episode"], int(seg["commit_frame"]), name, values, E0_SOURCE,
                                f.get("category", "")))
    return out


def run_of(source: str) -> Path:
    """The CARLA run directory a case source refers to."""
    if source == E0_SOURCE:
        return E0_RUN
    if source.startswith(CARLA_PREFIX):
        p = Path(source[len(CARLA_PREFIX):])
        return p if p.is_absolute() else ARTIFACTS / "carla" / p
    raise ValueError(f"no run directory for source {source!r}")


def index_dir(source: str) -> Path:
    """Where :mod:`relay.e0.index` writes the index of a source."""
    if source == E0_SOURCE:
        return ARTIFACTS / "e0"
    return ARTIFACTS / "sources" / source.replace(":", "_").replace("/", "_")


def run_cases(source: str, path: Optional[Path] = None) -> List[Case]:
    """Every maneuver of every indexed route of ``source`` that the library has a primitive for."""
    path = Path(path or index_dir(source) / "segments.jsonl")
    out: List[Case] = []
    for line in open(path):
        r = json.loads(line)
        hits = [int(c["frame"]) for c in r.get("collisions") or [] if c.get("frame") is not None]
        for seg in r["segments"]:
            name, values = library_name(seg["primitive"])
            if name is None:
                continue
            lo, hi = int(seg["commit_frame"]), int(seg["end_frame"]) + IMPLICATED_AFTER_FRAMES
            out.append(Case(r["episode"], lo, name, values, source,
                            "success" if r.get("success") else r.get("category", ""),
                            any(lo <= h <= hi for h in hits)))
    return out


def split(cases: List[Case], parts: Tuple[float, ...] = (0.5, 0.25, 0.25), seed: int = 0) -> List[List[Case]]:
    """Split cases by *episode* (a route never straddles two parts), in a fixed pseudo-random order."""
    import random

    episodes = sorted({c.episode for c in cases})
    random.Random(seed).shuffle(episodes)
    bounds, acc = [], 0.0
    for p in parts[:-1]:
        acc += p
        bounds.append(int(round(acc * len(episodes))))
    groups, lo = [], 0
    for hi in bounds + [len(episodes)]:
        groups.append(set(episodes[lo:hi]))
        lo = hi
    return [[c for c in cases if c.episode in g] for g in groups]


def world_of(case: Case):
    """The rebuilt world of a case (cached on disk: the first build needs the town map)."""
    if case.source == "synthetic":
        from relay.sim import synthetic

        return synthetic.world(case)
    run = run_of(case.source)
    sub = "" if case.source == E0_SOURCE else index_dir(case.source).name + "/"
    cache = ARTIFACTS / "cache" / "worlds" / f"{sub}{case.episode}@{case.frame}.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    from relay.sim.scenes import logged_world

    world = logged_world(case.episode, case.frame, run=run)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{id(world):x}.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(world, fh)
    tmp.replace(cache)
    return world


HANDOVER_PREFIX = "handover:"


def handover_cases(name: str, episode_regex: str = "", arm: str = "A") -> List[Case]:
    """The maneuvers the stack itself chose in the hand-over runs of ``tools/handover_eval.py --name name``.

    Every run of ``arm`` is indexed on first use (``python -m relay.e0.index --source carla:<name>/<run>``)
    and becomes its own case source, so a case's world is rebuilt from the run it came from.  Maneuvers
    committed before the hand-over (the replayed prefix and the warm-up, where the old run's controls
    drive) are left out: frame f is agent step f + 1, so the first own maneuver is at frame H - 1.
    """
    import re
    import subprocess
    import sys

    results = ARTIFACTS / "handover" / name / "results.jsonl"
    out: List[Case] = []
    for row in map(json.loads, open(results)):
        if row.get("arm") != arm or row.get("status") == "no result":
            continue
        if episode_regex and not re.search(episode_regex, row["episode"]):
            continue
        source = f"{CARLA_PREFIX}{name}/{Path(row['run']).name}"
        if not (index_dir(source) / "segments.jsonl").exists():
            subprocess.run([sys.executable, "-m", "relay.e0.index", "--source", source], check=True,
                           stdout=subprocess.DEVNULL)
        first = int(row["handover"]) - 1
        out.extend(c for c in run_cases(source) if c.frame >= first)
    return out


def stuck_bypass_cases(name: str, episode_regex: str = "", arm: str = "A", per_run: int = 3,
                       side: str = "left") -> List[Case]:
    """``lane_bypass`` asked at the moments a hand-over run sat stuck behind the blockage.

    A run that ended stuck (no collision, the ego moved < 5 m in its last 10 s) never committed a
    bypass, so no CARLA failure implicates one.  These cases put the bypass at the recovery
    commits after the hand-over of such runs (the first, the middle and the last, ``per_run``
    in all) with ``must_progress``: there, declining is a failure as much as a collision is.
    """
    import re

    results = ARTIFACTS / "handover" / name / "results.jsonl"
    out: List[Case] = []
    for row in map(json.loads, open(results)):
        if row.get("arm") != arm or row.get("success") or row.get("collisions") or row.get("status") == "no result":
            continue
        if row.get("moved_last_10s_m") is None or row["moved_last_10s_m"] >= 5.0:
            continue
        if episode_regex and not re.search(episode_regex, row["episode"]):
            continue
        source = f"{CARLA_PREFIX}{name}/{Path(row['run']).name}"
        first = int(row["handover"]) - 1
        frames = sorted({c.frame for c in run_cases(source) if c.frame >= first})
        if not frames:
            continue
        picks = sorted({frames[round(i * (len(frames) - 1) / max(1, per_run - 1))] for i in range(per_run)})
        out.extend(Case(row["episode"], f, "lane_bypass", {"side": side}, source, "stuck", True, True) for f in picks)
    return out


def located_bypass_cases(name: str, episode_regex: str = "", side: str = "left") -> List[Case]:
    """``lane_bypass`` at the decisions ``tools/locate_stuck.py`` located in the stuck hand-over runs.

    A located decision is one where, by the CARLA ground truth, the ego stood stopped behind a
    static blocker with a drivable lane on the left and a gap in it of at least ``GAP_S`` seconds,
    and still did not get out.  ``must_progress``: declining there is a failure.
    """
    import re
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    from locate_stuck import feasible

    path = ARTIFACTS / "handover" / name / "stuck_frames.jsonl"
    out: List[Case] = []
    for f in map(json.loads, open(path)):
        if feasible(f) and (not episode_regex or re.search(episode_regex, f["episode"])):
            out.append(Case(f["episode"], int(f["frame"]), "lane_bypass", {"side": side},
                            f"{CARLA_PREFIX}{name}/{f['run']}", "stuck", True, True))
    return out
