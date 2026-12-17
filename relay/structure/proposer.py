"""The proposer M: from a diagnosis to candidate changes.

M is fixed for a whole experiment and is not part of the repairer.  Everything
a repairer has learned reaches M through the request: the plays that matched
the failure, what their queries found, and the evidence gathered so far.

Backends:

* :class:`relay.structure.claude.ClaudeProposer`  the coding model, working through the tools Q;
* :class:`GridProposer`       no model: a fixed menu of parameter changes chosen by the symptom.
                              It exists so that the loop, the ledger and the refit can be run and
                              tested offline, and as a floor for what M adds;
* :class:`ScriptedProposer`   returns candidates it was given (tests, replays of a recorded run).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from relay.ledger.record import Evidence, Failure, Record
from relay.library.spec import Arg
from relay.library.store import load_library
from relay.repairer.plays import Finding, Play, PlayBook, draft_from_ledger
from relay.structure import edits
from relay.structure.candidate import Candidate, Prediction
from relay.structure.probe import Probe


@dataclass
class Request:
    failure: Failure
    probe: Probe                             # the latest trace: the failure, or the partially repaired vehicle
    library: Path                            # the copy the candidates will be applied to
    parent: str                              # the version name every candidate must carry
    evidence: Evidence = field(default_factory=Evidence)
    findings: Sequence[Finding] = ()         # what the repairer's matching plays found on the trace
    excluded: Sequence[str] = ()             # causes already refuted in this investigation
    n: int = 4                               # how many candidates to write
    context: str = ""                        # extra text for the model (the retrieval baseline uses it)
    situation: str = ""                      # what happened in CARLA at this failure (relay.structure.situation)


@dataclass
class Proposal:
    candidates: List[Candidate] = field(default_factory=list)
    diagnosis: str = ""
    dropped: List[Tuple[str, str]] = field(default_factory=list)     # (candidate, why it was not usable)


class ProposerError(RuntimeError):
    pass


class Proposer(Protocol):
    name: str

    def propose(self, request: Request) -> Proposal: ...

    def draft_plays(self, records: Sequence[Record], plays: PlayBook,
                    probe_of: Callable[[Record], Optional[Probe]]) -> List[Play]: ...


def usable(candidates: Sequence[Candidate], library: Path) -> Tuple[List[Candidate], List[Tuple[str, str]]]:
    """Split candidates into those that apply to ``library`` and those that do not (with the reason)."""
    good, bad, seen = [], [], set()
    for c in candidates:
        key = edits.to_json(c)
        if key in seen:
            continue
        seen.add(key)
        why = edits.check(c, library)
        if why is None:
            good.append(c)
        else:
            bad.append((edits.describe(c), why))
    return good, bad


# --------------------------------------------------------------------------- no model
_MARGIN = ("gap", "margin", "clearance", "clear", "look_ahead")
_SPEED = ("speed", "accel")


def _kind(name: str) -> str:
    if any(k in name for k in _MARGIN):
        return "margin"
    if any(k in name for k in _SPEED):
        return "speed"
    if name.endswith("_s"):
        return "time"
    return "other"


# symptom -> [(parameter kind, factor, predicted quantity, direction)], in the order they are proposed
_MENU: Dict[str, List[Tuple[str, float, str, str]]] = {
    "collision/planned": [("margin", 1.5, "plan_clearance_m", "increase"), ("speed", 0.67, "clearance_m", "increase"),
                          ("margin", 2.5, "plan_clearance_m", "increase")],
    "collision/tracking": [("speed", 0.67, "across_error_m", "decrease"), ("time", 1.5, "heading_error_deg", "decrease"),
                           ("margin", 1.5, "clearance_m", "increase")],
    "collision/unseen": [("speed", 0.67, "clearance_m", "increase"), ("margin", 1.5, "clearance_m", "increase")],
    "off_road/planned": [("margin", 1.5, "edge_margin_m", "increase"), ("speed", 0.67, "edge_margin_m", "increase")],
    "off_road/tracking": [("speed", 0.67, "across_error_m", "decrease"), ("time", 1.5, "heading_error_deg", "decrease")],
    "timeout": [("time", 0.67, "time_s", "decrease")],
}
_FALLBACK = [("margin", 1.5, "clearance_m", "increase"), ("speed", 0.67, "clearance_m", "increase")]


class GridProposer:
    """A fixed menu of parameter changes, chosen by the symptom.  No model, no diagnosis."""

    name = "grid"

    def propose(self, request: Request) -> Proposal:
        primitive = request.failure.primitive
        prim = load_library(request.library)[primitive]
        menu = _MENU.get(request.failure.symptom, _FALLBACK)
        rounds: List[List[Candidate]] = []
        for kind, factor, quantity, direction in menu:
            row = []
            for name, value in prim.params.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)) or _kind(name) != kind:
                    continue
                new = round(value * factor, 3) if value else (0.5 if factor > 1 else 0.0)
                verb = "raise" if new > value else "lower"
                cause = f"{name} is too {'small' if new > value else 'large'} ({value:g})"
                if cause in request.excluded or new == value:
                    continue
                row.append(Candidate(primitive, "param", request.parent, change={"set": {name: new}},
                                     prediction=Prediction(quantity, direction, statement=f"{verb} {name}"),
                                     rationale=cause))
            rounds.append(row)
        ordered: List[Candidate] = []
        while any(rounds):                        # one from each menu line in turn, so the list stays varied
            for row in rounds:
                if row:
                    ordered.append(row.pop(0))
        if any(isinstance(a, Arg) for a in prim.args) and "the argument range is wrong" not in request.excluded:
            ordered.insert(min(1, len(ordered)), Candidate(primitive, "range", request.parent,
                                                           rationale="the argument range is wrong"))
        good, bad = usable(ordered, request.library)
        return Proposal(good[:request.n], diagnosis=f"menu for {request.failure.symptom or 'unknown symptom'}",
                        dropped=bad)

    def draft_plays(self, records, plays, probe_of) -> List[Play]:
        return draft_from_ledger(records, probe_of)


class ScriptedProposer:
    """Returns the candidates it was constructed with (per primitive, or one list for all)."""

    name = "scripted"

    def __init__(self, script: Any, plays: Sequence[Play] = ()) -> None:
        self.script, self.plays = script, list(plays)
        self.requests: List[Request] = []

    def propose(self, request: Request) -> Proposal:
        self.requests.append(request)
        items = self.script(request) if callable(self.script) else (
            self.script.get(request.failure.primitive, []) if isinstance(self.script, Mapping) else self.script)
        cands = [Candidate(**{**c.to_json(), "parent": request.parent,
                              "prediction": c.prediction}) for c in items if c.rationale not in request.excluded]
        good, bad = usable(cands, request.library)
        return Proposal(good[:request.n], "scripted", bad)

    def draft_plays(self, records, plays, probe_of) -> List[Play]:
        return list(self.plays)
