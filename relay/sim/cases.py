"""Cases: the unit a library is rehearsed on in the proxy.

A case is one maneuver of a logged run: the scene at the frame where the
harness committed to a primitive, and the primitive (with its categorical
arguments, such as the side) that was chosen there.  Rolling the current
library out on a case answers "what would this library do at that moment";
a case whose rollout ends in a collision, off the road or in a timeout is a
failure for the investigation loop.

The cases come from the CARLA evaluation being improved (``relay.paths.EVAL_RUN``,
id ``EVAL_ID``): every maneuver the harness committed there with a primitive the
library defines (:func:`eval_cases`).  Harness primitive names map onto the library
through :func:`library_name`.  When a ``relay.diagnose`` output is given, a case
whose commit is the one a diagnosed failure event belongs to carries that event's
cluster in ``category``.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from relay.paths import ARTIFACTS, EVAL_ID, EVAL_RUN

FRAME_HZ = 20                    # evaluator ticks per simulated second (frame index = sim time * 20)
_SIDED = {"lane_bypass": "lane_bypass", "lane": "lane_change", "swerve": "swerve", "back": "back",
          "back_bypass": "back_bypass"}
_PLAIN = ("creep", "creep_back", "three_point")


def library_name(old: str) -> Tuple[Optional[str], Dict[str, Any]]:
    """Harness primitive name -> (library primitive, categorical arguments); ``(None, {})`` if there is none."""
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
    source: str = EVAL_ID
    category: str = ""                           # diagnosed cluster of this commit, else how the route ended

    @property
    def id(self) -> str:
        tail = "".join(f",{k}={v}" for k, v in sorted(self.values.items()))
        return f"{self.source}/{self.episode}@{self.frame}:{self.primitive}{tail}"

    def to_json(self) -> Dict[str, Any]:
        return {"episode": self.episode, "frame": self.frame, "primitive": self.primitive,
                "values": dict(self.values), "source": self.source, "category": self.category}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Case":
        return cls(**dict(data))

    def __hash__(self) -> int:
        return hash(self.id)


def _diagnosed_commits(diagnosis: Optional[Path]) -> Dict[str, List[Tuple[float, str]]]:
    """episode -> [(commit sim time, cluster id)] of the diagnosed failure events."""
    out: Dict[str, List[Tuple[float, str]]] = {}
    if diagnosis is None or not (Path(diagnosis) / "failures.jsonl").exists():
        return out
    for line in open(Path(diagnosis) / "failures.jsonl"):
        f = json.loads(line)
        t = (f.get("event") or {}).get("commit_t")
        if t is not None:
            out.setdefault(f["episode"], []).append((float(t), f.get("cluster") or f.get("symptom") or "failure"))
    return out


def eval_cases(run: Path = EVAL_RUN, source: str = EVAL_ID, diagnosis: Optional[Path] = None,
               episodes: Optional[List[str]] = None) -> List[Case]:
    """Every maneuver committed in the evaluation with a primitive the library defines."""
    from relay.diagnose.evidence import episode_ids, episode_name, log_path, scan_log
    from relay.sim.outcomes import load_outcomes

    run = Path(run)
    route = {o.route_id: o.category for o in load_outcomes(run)}
    diagnosed = _diagnosed_commits(diagnosis)
    out: List[Case] = []
    for eid in episodes or episode_ids(run):
        if eid not in route:
            continue                                   # scored file without a record (never started)
        name = episode_name(run, eid)
        for c in scan_log(log_path(run, eid))["commits"]:
            prim, values = library_name(c["primitive"])
            if prim is None:
                continue
            cluster = next((k for t, k in diagnosed.get(name, []) if abs(t - c["t"]) <= 0.5), "")
            out.append(Case(name, int(round(c["t"] * FRAME_HZ)), prim, values, source, cluster or route[eid]))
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
    if case.source != EVAL_ID:
        raise ValueError(f"no scene source for {case.source!r} (the evaluation in use is {EVAL_ID}: {EVAL_RUN})")
    cache = ARTIFACTS / "cache" / "worlds" / case.source / f"{case.episode}@{case.frame}.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    from relay.sim.scenes import logged_world

    world = logged_world(case.episode, case.frame, run=EVAL_RUN)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{id(world):x}.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(world, fh)
    tmp.replace(cache)
    return world
