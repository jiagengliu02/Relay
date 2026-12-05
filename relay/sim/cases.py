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
_PLAIN = ("creep", "creep_back", "three_point")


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
    if case.source != E0_SOURCE:
        raise ValueError(f"no scene source for {case.source!r}")
    cache = ARTIFACTS / "cache" / "worlds" / f"{case.episode}@{case.frame}.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    from relay.sim.scenes import logged_world

    world = logged_world(case.episode, case.frame, run=E0_RUN)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{id(world):x}.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(world, fh)
    tmp.replace(cache)
    return world
