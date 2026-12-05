"""Find the failures of a library on a set of cases and group them by primitive and symptom.

A failure is a case whose nominal rollout (default arguments, no start
perturbation) under the given library ends in a collision, off the road, in a
timeout or in an error.  The symptom comes from aligning the planned and the
driven path (:func:`relay.structure.tools_q.symptom`): a plan that itself
enters the obstacle is a different problem from a clear plan the vehicle did
not follow, and from an obstacle the primitive was never shown.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from relay.ledger.record import Failure
from relay.sim.cases import Case
from relay.sim.runner import Result, Runner, Task


@dataclass(frozen=True)
class FailureCase:
    case: Case
    result: Result                   # the nominal rollout that failed

    @property
    def failure(self) -> Failure:
        """The ledger's ``g``."""
        return Failure(id=self.case.id, episode=self.case.episode, source=self.case.source,
                       primitive=self.case.primitive, symptom=self.result.symptom, frame=self.case.frame)


@dataclass
class Cluster:
    primitive: str
    symptom: str
    members: List[FailureCase] = field(default_factory=list)

    @property
    def key(self) -> Tuple[str, str]:
        return self.primitive, self.symptom


def collect(runner: Runner, library: Path, cases: Sequence[Case]) -> Tuple[List[FailureCase], List[Case]]:
    """Nominal rollout of every case: ``(failures, cases the library handles)``."""
    results = runner.run(library, [Task(c, 0, "default") for c in cases])
    failures = [FailureCase(c, r) for c, r in zip(cases, results) if r.failed]
    passing = [c for c, r in zip(cases, results) if not r.failed]
    return failures, passing


def cluster(failures: Sequence[FailureCase]) -> List[Cluster]:
    """Clusters by (primitive, symptom), largest first."""
    groups: Dict[Tuple[str, str], Cluster] = {}
    for f in failures:
        key = (f.case.primitive, f.result.symptom)
        groups.setdefault(key, Cluster(*key)).members.append(f)
    return sorted(groups.values(), key=lambda c: (-len(c.members), c.key))
