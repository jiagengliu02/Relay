"""Diagnostic plays: what a repairer has learned about *how to investigate*.

A play says, for a kind of failure,

* ``when``     which failures it applies to (primitive and symptom; either may be empty);
* ``query``    which tool of Q to call on the failure trace, with which arguments;
* ``observe``  what in the answer would support the cause it names (a field, a comparison, a value);
* ``then``     what to try once the cause is supported (the operation, optionally the step or
               guard and a hint), and ``otherwise`` how to go on when it is contradicted.

Plays never add tools; they only say when to call which.  A play is retained
only after a *replay* against the ledger: on every record it cites, it must
fire, its observation must hold on the trace that was available when that
trial was chosen, and the trial must have confirmed the cause (the candidate's
prediction held).  On the other records where it fires and its observation
holds, trials of the kind it recommends must not have been refuted more often
than ``max_against`` allows.  Each retained play keeps the ids of the records
it cites and the result of its replay, and a revision replaces its
predecessor under the same id with the next version number.
"""
from __future__ import annotations

import json
import operator
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from relay.ledger.record import Failure, Record
from relay.structure import tools_q
from relay.structure.candidate import OPERATIONS, Candidate
from relay.structure.probe import Probe, lookup

OPS: Dict[str, Callable[[Any, Any], bool]] = {
    "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
    "==": operator.eq, "!=": operator.ne,
}


class PlayError(ValueError):
    pass


@dataclass(frozen=True)
class Play:
    id: str
    when: Mapping[str, str] = field(default_factory=dict)        # {"primitive": ..., "symptom": ...}
    query: Mapping[str, Any] = field(default_factory=dict)       # {"tool": ..., "args": {...}}
    observe: Mapping[str, Any] = field(default_factory=dict)     # {"field": ..., "op": ..., "value": ...}
    cause: str = ""
    then: Mapping[str, Any] = field(default_factory=dict)        # {"operation": ..., "step": ..., "hint": ...}
    otherwise: str = ""
    evidence: Tuple[str, ...] = ()                               # ledger trial ids the play cites
    version: int = 1
    replay: Mapping[str, Any] = field(default_factory=dict)      # result of the replay that retained it

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence", tuple(self.evidence))
        if not self.id or not str(self.id).replace("_", "").replace("-", "").isalnum():
            raise PlayError(f"play id {self.id!r} must be a short identifier")
        tool = self.query.get("tool")
        if tool not in tools_q.TOOLS:
            raise PlayError(f"play {self.id}: query tool must be one of {sorted(tools_q.TOOLS)}")
        if self.observe:
            if self.observe.get("op") not in OPS or "field" not in self.observe or "value" not in self.observe:
                raise PlayError(f"play {self.id}: observe needs field, op (one of {sorted(OPS)}) and value")
        op = self.then.get("operation")
        if op not in OPERATIONS:
            raise PlayError(f"play {self.id}: then.operation must be one of {OPERATIONS}")

    # -- firing ---------------------------------------------------------------------
    def fires(self, failure: Failure) -> bool:
        """Uses only what is known before any trial: the failure's primitive and symptom."""
        return all(not want or want == getattr(failure, key, "")
                   for key, want in ((k, self.when.get(k, "")) for k in ("primitive", "symptom")))

    def supported(self, probe: Probe) -> Optional[bool]:
        """Run the play's query on the trace; ``None`` when the answer lacks the field."""
        try:
            answer = probe.call(self.query["tool"], **dict(self.query.get("args", {})))
        except (TypeError, ValueError):
            return None
        if not self.observe:
            return True
        got = lookup(answer, str(self.observe["field"]))
        if got is None:
            return None
        try:
            return bool(OPS[self.observe["op"]](got, self.observe["value"]))
        except TypeError:
            return None

    def points_at(self, candidate: Candidate) -> bool:
        if candidate.operation != self.then.get("operation"):
            return False
        step = self.then.get("step")
        return not step or step == candidate.step or step in dict(candidate.change.get("set", {}))

    def text(self) -> str:
        when = " and ".join(f"{k} is {v}" for k, v in self.when.items() if v) or "any failure"
        args = json.dumps(dict(self.query.get("args", {})), sort_keys=True)
        see = "the answer" if not self.observe else \
            f"{self.observe['field']} {self.observe['op']} {self.observe['value']}"
        then = self.then.get("operation", "")
        if self.then.get("step"):
            then += f" on {self.then['step']}"
        if self.then.get("hint"):
            then += f" ({self.then['hint']})"
        lines = [f"[{self.id} v{self.version}] When {when}: call {self.query['tool']}{args}.",
                 f"  If {see}, that supports: {self.cause or 'the cause this play names'}. Then try: {then}."]
        if self.otherwise:
            lines.append(f"  Otherwise: {self.otherwise}")
        return "\n".join(lines)

    def to_json(self) -> Dict[str, Any]:
        out = asdict(self)
        out["evidence"] = list(self.evidence)
        return out

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Play":
        return cls(**dict(data))


@dataclass
class Finding:
    play: Play
    supported: Optional[bool]


class PlayBook:
    """The plays T_t of one repairer."""

    def __init__(self, plays: Sequence[Play] = ()) -> None:
        self.plays: Dict[str, Play] = {p.id: p for p in plays}

    def __len__(self) -> int:
        return len(self.plays)

    def __iter__(self):
        return iter(self.plays.values())

    def matching(self, failure: Failure) -> List[Play]:
        return [p for p in self.plays.values() if p.fires(failure)]

    def investigate(self, failure: Failure, probe: Probe) -> List[Finding]:
        """Run every matching play's query on the trace (the queries become evidence through the probe)."""
        return [Finding(p, p.supported(probe)) for p in self.matching(failure)]

    @staticmethod
    def support(findings: Sequence[Finding], candidate: Candidate) -> float:
        """How many supported plays point at ``candidate``."""
        return float(sum(1 for f in findings if f.supported and f.play.points_at(candidate)))

    def retain(self, play: Play, replay: Mapping[str, Any]) -> Play:
        """Add a play that passed its replay; a play with a known id becomes its next version."""
        old = self.plays.get(play.id)
        kept = replace(play, version=(old.version + 1) if old else 1, replay=dict(replay))
        self.plays[play.id] = kept
        return kept

    def to_json(self) -> List[Dict[str, Any]]:
        return [p.to_json() for p in self.plays.values()]

    @classmethod
    def from_json(cls, data: Sequence[Mapping[str, Any]]) -> "PlayBook":
        return cls([Play.from_json(d) for d in data])

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> "PlayBook":
        return cls.from_json(json.loads(Path(path).read_text()))

    def copy(self) -> "PlayBook":
        return PlayBook(list(self.plays.values()))


# --------------------------------------------------------------------------- replay
def confirmed(record: Record) -> Optional[bool]:
    """Whether the trial confirmed its diagnosis; ``None`` when it could not tell (no prediction, collapse)."""
    y = record.outcome
    if y is None or y.kind == "range_collapse":
        return None
    if y.prediction_held is None:
        return True if y.installed else None
    return bool(y.prediction_held)


ProbeOf = Callable[[Record], Optional[Probe]]


def replay(play: Play, records: Sequence[Record], probe_of: ProbeOf, *, min_cited: int = 1,
           max_against: float = 0.25) -> Dict[str, Any]:
    """Replay ``play`` against the records it cites and against counterexamples.

    ``probe_of(record)`` gives a probe on the trace that was available when the
    record's trial was chosen (so the play sees nothing from later).
    """
    by_id = {r.trial_id: r for r in records}
    missing = [t for t in play.evidence if t not in by_id]
    result: Dict[str, Any] = {"retained": False, "cited": len(play.evidence), "agree": 0, "against": 0,
                              "notes": []}
    if missing:
        result["notes"].append(f"cites unknown trials {missing}")
        return result
    if len(play.evidence) < min_cited:
        result["notes"].append(f"cites {len(play.evidence)} records, needs {min_cited}")
        return result

    def holds(record: Record) -> Optional[bool]:
        probe = probe_of(record)
        return None if probe is None else play.supported(probe)

    for tid in play.evidence:
        r = by_id[tid]
        if not play.fires(r.failure):
            result["notes"].append(f"{tid}: the play does not fire on this failure")
        elif not play.points_at(r.trial.candidate):
            result["notes"].append(f"{tid}: the trial is not of the kind the play recommends")
        elif confirmed(r) is not True:
            result["notes"].append(f"{tid}: the trial did not confirm its diagnosis")
        elif holds(r) is not True:
            result["notes"].append(f"{tid}: the observation does not hold on the trace")
        else:
            result["agree"] += 1
    if result["agree"] < len(play.evidence):
        return result
    for r in records:
        if r.trial_id in play.evidence or not play.fires(r.failure) or not play.points_at(r.trial.candidate):
            continue
        if confirmed(r) is False and holds(r) is True:
            result["against"] += 1
            result["notes"].append(f"{r.trial_id}: fires and is supported, but the trial was refuted")
    total = result["agree"] + result["against"]
    result["retained"] = result["against"] / total <= max_against
    return result


# --------------------------------------------------------------------------- drafting without a model
# scalar fields of tool answers a drafted play may condition on
_FIELDS = (("contact", {}, "plan_gap_to_object_m"), ("contact", {}, "speed_mps"), ("contact", {}, "object_ahead_m"),
           ("contact", {}, "heading_error_deg"), ("contact", {}, "across_error_m"),
           ("summary", {}, "max_heading_error_deg"), ("summary", {}, "max_across_error_m"),
           ("summary", {}, "start_speed_mps"), ("summary", {}, "duration_s"))


def draft_from_ledger(records: Sequence[Record], probe_of: ProbeOf, min_support: int = 2) -> List[Play]:
    """Draft plays by rule induction (the stand-in for M's drafting when no model is attached).

    For each (primitive, symptom, operation, step) with at least
    ``min_support`` confirmed trials, look for one tool field and threshold
    that separates the failures where such trials were confirmed from those
    where they were refuted; without refuted trials the play has no
    observation and fires on the trigger alone.
    """
    groups: Dict[Tuple[str, str, str, str], Dict[bool, List[Record]]] = {}
    for r in records:
        c = confirmed(r)
        if c is None:
            continue
        cand = r.trial.candidate
        target = cand.step or next(iter(dict(cand.change.get("set", {}))), "")
        key = (r.failure.primitive, r.failure.symptom, cand.operation, target)
        groups.setdefault(key, {True: [], False: []})[c].append(r)
    drafts: List[Play] = []
    for (primitive, symptom, op, target), split in sorted(groups.items()):
        yes, no = split[True], split[False]
        if len(yes) < min_support:
            continue
        query, observe = {"tool": "summary", "args": {}}, {}
        if no:
            best = None
            for tool, args, name in _FIELDS:
                def values(rs):
                    out = []
                    for r in rs:
                        probe = probe_of(r)
                        v = None if probe is None else lookup(probe.call(tool, **args), name)
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            out.append(float(v))
                    return out
                a, b = values(yes), values(no)
                if len(a) < len(yes) or not b:
                    continue
                for cmp, lo, hi in ((">", max(b), min(a)), ("<", max(a), min(b))):
                    if lo < hi and (best is None or hi - lo > best[0]):
                        best = (hi - lo, tool, args, name, cmp, round(0.5 * (lo + hi), 3))
            if best is None:
                continue                        # nothing tells the confirmed cases from the refuted ones
            _gap, tool, args, name, cmp, value = best
            query, observe = {"tool": tool, "args": dict(args)}, {"field": name, "op": cmp, "value": value}
        slug = "_".join(x.replace("/", "_") for x in (primitive, symptom, op, target) if x)
        drafts.append(Play(id=slug, when={"primitive": primitive, "symptom": symptom}, query=query,
                           observe=observe, cause=f"what the confirmed {op} trials on {target or primitive} fixed",
                           then={"operation": op, "step": target},
                           otherwise="look for another cause; this one was refuted under other observations",
                           evidence=tuple(r.trial_id for r in yes)))
    return drafts
