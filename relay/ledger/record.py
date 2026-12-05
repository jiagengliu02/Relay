"""What one ledger record ``(g, x, a, y)`` contains.

* ``g`` :class:`Failure`   the failure under investigation;
* ``x`` :class:`Evidence`  everything known when the trial was chosen: the
  failure trace and each result obtained so far in the investigation;
* ``a`` :class:`Trial`     the candidate that was tested and how it came to be
  tested (its rank, whether it was an exploration draw);
* ``y`` :class:`Outcome`   what happened: an installation, a rejection with a
  confirmed or refuted prediction, or a range collapse.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple

from relay.structure.candidate import Candidate

# installed              : prediction held (if any) and the install rule passed
# confirmed_insufficient : prediction held, install rule failed (a real cause, too small a change)
# refuted                : prediction failed (not installed even if the target improved)
# rejected               : a range-only candidate (no prediction) that failed the install rule
# range_collapse         : no admissible range made the candidate work
OUTCOMES = ("installed", "confirmed_insufficient", "refuted", "rejected", "range_collapse")
EVIDENCE_KINDS = ("trace", "query", "trial")


def canonical(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(data: Any) -> str:
    return hashlib.sha256(canonical(data).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Failure:
    id: str                          # unique, e.g. "<run>/<episode>@<commit frame>"
    episode: str
    source: str                      # the run that produced the failure
    primitive: str = ""              # the primitive that was executing ("" if none)
    symptom: str = ""                # cluster label
    frame: Optional[int] = None      # commit frame of the failed maneuver

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvidenceItem:
    """One thing the repairer knew.

    ``kind`` is ``trace`` (a planned-vs-driven trace; of the failure, or of the
    partially repaired vehicle), ``query`` (a result of a tool in Q) or
    ``trial`` (the outcome of an earlier trial, ``ref`` being its id).
    """

    kind: str
    ref: str
    data: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in EVIDENCE_KINDS:
            raise ValueError(f"evidence kind must be one of {EVIDENCE_KINDS}, got {self.kind!r}")

    def to_json(self) -> Dict[str, Any]:
        return {"kind": self.kind, "ref": self.ref, "data": dict(self.data)}


@dataclass(frozen=True)
class Evidence:
    items: Tuple[EvidenceItem, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "items", tuple(self.items))

    def plus(self, *items: EvidenceItem) -> "Evidence":
        return Evidence(self.items + tuple(items))

    @property
    def digest(self) -> str:
        return digest([i.to_json() for i in self.items])

    def to_json(self) -> Dict[str, Any]:
        return {"items": [i.to_json() for i in self.items], "digest": self.digest}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Evidence":
        return cls(tuple(EvidenceItem(**i) for i in data["items"]))


@dataclass(frozen=True)
class Trial:
    candidate: Candidate
    index: int = 0                   # position within the investigation's budget B (0-based)
    order: int = 0                   # position in the proposer's own list (0 = written first)
    support: float = 0.0             # how many of the repairer's plays pointed at this candidate
    rank: int = 0                    # position the ranker gave it among the open candidates (0 = top)
    pool: int = 1                    # how many candidates were open when it was chosen
    score: Optional[float] = None    # ranker estimate of P(install), if a ranker scored it
    explored: bool = False           # drawn uniformly (the epsilon branch) and not by rank

    def to_json(self) -> Dict[str, Any]:
        out = asdict(self)
        out["candidate"] = self.candidate.to_json()
        return out

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Trial":
        data = dict(data)
        return cls(candidate=Candidate.from_json(data.pop("candidate")), **data)


@dataclass(frozen=True)
class Outcome:
    kind: str
    prediction_held: Optional[bool] = None       # None for a candidate without a prediction
    partial: bool = False                        # corrected part of the failure; kept on the scratch copy
    ranges: Mapping[str, Any] = field(default_factory=dict)    # refined argument ranges, if refinement ended
    metrics: Mapping[str, float] = field(default_factory=dict)  # candidate minus current: dS_tgt, dS_reg, dc1, dc2
    rollouts: int = 0                            # simulator rollouts the trial cost
    version: str = ""                            # library version created by an installation
    note: str = ""

    def __post_init__(self) -> None:
        if self.kind not in OUTCOMES:
            raise ValueError(f"outcome must be one of {OUTCOMES}, got {self.kind!r}")
        if self.kind == "installed" and self.prediction_held is False:
            raise ValueError("a candidate whose prediction failed is never installed")
        if self.kind == "refuted" and self.prediction_held is not False:
            raise ValueError("'refuted' means the prediction failed")
        if self.kind == "confirmed_insufficient" and self.prediction_held is not True:
            raise ValueError("'confirmed_insufficient' means the prediction held")

    @property
    def installed(self) -> bool:
        return self.kind == "installed"

    def to_json(self) -> Dict[str, Any]:
        out = asdict(self)
        out["ranges"], out["metrics"] = dict(self.ranges), dict(self.metrics)
        return out


@dataclass(frozen=True)
class Record:
    trial_id: str
    round: int
    failure: Failure
    evidence: Evidence
    trial: Trial
    outcome: Optional[Outcome]       # None while the trial is still running

    @property
    def closed(self) -> bool:
        return self.outcome is not None
