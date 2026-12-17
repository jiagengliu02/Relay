"""What an investigation works with: the stores, the runner, the proposer and the settings."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from relay.ledger.ledger import Ledger
from relay.ledger.record import Record
from relay.library.spec import Arg
from relay.library.store import LibraryStore, load_library
from relay.range.env import RangeConfig, RangeEnv
from relay.range.ppo import PPOConfig
from relay.rehearsal.gate import Thresholds
from relay.sim.cases import Case
from relay.sim.runner import Runner, Task
from relay.structure import edits
from relay.structure.candidate import Candidate
from relay.structure.probe import Probe
from relay.structure.proposer import Proposer

REHEARSAL_SEED0 = 100            # rehearsal seeds: disjoint from the ones a range was refined on (0..)
AUDIT_SEED0 = 10_000             # audit seeds: never seen during an investigation


@dataclass(frozen=True)
class LoopConfig:
    budget: int = 4                  # B: trials per failure, rejected candidates included
    epsilon: float = 0.2             # exploration rate of the ranker
    candidates: int = 4              # candidates asked of the proposer per request
    reproposals: int = 1             # times the proposer is asked again within one investigation
    target_seeds: int = 8            # paired-rehearsal rollouts per target case and side
    regression_seeds: int = 2
    regression_cases: int = 8
    audit_seeds: int = 8
    targets: str = "all"             # which proxy failures are investigated: all | implicated (by a real
                                     # CARLA failure of the source run, see relay.sim.cases.run_cases)
    target_regex: str = ""           # only failures whose episode matches this regex are investigated
                                     # (e.g. one scenario category); every case still counts for regressions
    refit_refinements: int = 8       # refinements of a round the range policy is updated on
    range: RangeConfig = RangeConfig()
    thresholds: Thresholds = Thresholds()
    ppo: PPOConfig = PPOConfig()
    seed: int = 0


@dataclass
class Context:
    store: LibraryStore
    ledger: Ledger
    runner: Runner
    proposer: Proposer
    pool: List[Case]                         # the improvement cases (targets come from here, and regressions)
    cfg: LoopConfig = LoopConfig()
    reroute: Dict[str, str] = field(default_factory=dict)   # case id -> primitive now answering that scene
    _nominal: Dict[Tuple[str, str], List[Case]] = field(default_factory=dict, repr=False)
    _scratch: Dict[Tuple[str, bool], Path] = field(default_factory=dict, repr=False)
    _probes: Dict[Tuple[str, str], Probe] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        file = self._reroute_file
        if file.exists():
            self.reroute.update(json.loads(file.read_text()))

    # -- scenes answered by a newly added primitive -------------------------------------
    @property
    def _reroute_file(self) -> Path:
        return self.ledger.path.with_suffix(".reroute.json")

    def routed(self, case: Case) -> Case:
        """The case as the current library answers it.

        The proxy has no System 2 to pick a primitive.  When a new primitive
        was installed for a scene, that scene is rolled out with it from then
        on; whether System 2 really picks it is for the CARLA runs to show.
        """
        name = self.reroute.get(case.id)
        return case if not name else replace(case, primitive=name)

    def set_route(self, case: Case, primitive: str) -> None:
        self.reroute[case.id] = primitive
        self._reroute_file.write_text(json.dumps(self.reroute, indent=1, sort_keys=True) + "\n")

    # -- regression cases ---------------------------------------------------------------
    def regression_for(self, case: Case, library: Path) -> List[Case]:
        """Cases of the same primitive that ``library`` handles in its nominal rollout (never the target scene).

        Scenes this ledger already repaired come first, so a later change
        cannot quietly undo an earlier repair; the rest is spread over the pool.
        """
        digest = load_library(library).digest
        key = (digest, case.primitive)
        if key not in self._nominal:
            same = [c for c in (self.routed(c) for c in self.pool) if c.primitive == case.primitive]
            results = self.runner.run(library, [Task(c, 0, "default") for c in same])
            self._nominal[key] = [c for c, r in zip(same, results) if r.outcome == "success"]
        ok = [c for c in self._nominal[key] if (c.episode, c.frame) != (case.episode, case.frame)]
        n = self.cfg.regression_cases
        if len(ok) <= n:
            return ok
        repaired = {(r.failure.episode, r.failure.frame) for r in self.ledger.records() if r.outcome.installed}
        pinned = [c for c in ok if (c.episode, c.frame) in repaired][:n]
        rest = [c for c in ok if c not in pinned]
        k = n - len(pinned)
        return pinned + [rest[int(i * len(rest) / k)] for i in range(k)]       # deterministic

    # -- rebuilding what a past trial ran on ----------------------------------------------
    @staticmethod
    def case_of(record: Record) -> Case:
        trace = next(i for i in record.evidence.items if i.kind == "trace")
        return Case.from_json(trace.data["case"])

    @staticmethod
    def kept_before(record: Record) -> List[Candidate]:
        """Partial repairs that were on the working copy when the record's trial was chosen."""
        return [Candidate.from_json(i.data["candidate"]) for i in record.evidence.items
                if i.kind == "trial" and i.data.get("partial")]

    def materialize(self, record: Record, own: bool = True) -> Optional[Path]:
        """A scratch copy holding the library the record's trial ran on (``own=False``: just before it)."""
        key = (record.trial_id, own)
        if key not in self._scratch:
            cand = record.trial.candidate
            work = self.store.scratch(cand.parent)
            try:
                for kept in self.kept_before(record):
                    edits.apply(kept, work)
                if own:
                    edits.apply(cand, work)
            except edits.EditError:
                self.store.discard(work)
                work = None
            self._scratch[key] = work
        return self._scratch[key]

    def probe_of(self, record: Record) -> Optional[Probe]:
        """A probe on the trace that was the latest one when the record's trial was chosen."""
        if self.kept_before(record):
            library = self.materialize(record, own=False)
        else:
            library = self.store.path(record.trial.candidate.parent)
        if library is None:
            return None
        traces = [i for i in record.evidence.items if i.kind == "trace"]
        case = Case.from_json(traces[-1].data["case"])
        key = (case.id, load_library(library).digest)
        if key not in self._probes:
            self._probes[key] = Probe(self.runner.trace(library, case), library)
        return self._probes[key]

    def refinements(self, records: Sequence[Record]) -> List[Callable[[], RangeEnv]]:
        """Fresh range-refinement episodes over the failures of ``records`` (for the PPO update)."""
        out, seen = [], set()
        for r in records:
            if r.outcome is None:
                continue
            cand = r.trial.candidate
            key = (r.failure.id, edits.to_json(cand))
            if key in seen:
                continue
            seen.add(key)
            work = self.materialize(r)
            if work is None:
                continue
            lib = load_library(work)
            case = self.case_of(r)
            run_case = replace(case, primitive=cand.primitive) if cand.operation == "new" else case
            if run_case.primitive not in lib.primitives:
                continue
            prim = lib[run_case.primitive]
            if not any(isinstance(a, Arg) for a in prim.args):
                continue
            regression = [] if cand.operation == "new" else self.regression_for(case, self.store.path(cand.parent))
            out.append(lambda work=work, prim=prim, lib=lib, run_case=run_case, regression=regression: RangeEnv(
                self.runner, work, prim, lib.range_of(prim.name), [run_case], regression, self.cfg.range))
            if len(out) >= self.cfg.refit_refinements:
                break
        return out

    def cleanup(self) -> None:
        """Remove the scratch copies made to rebuild past trials."""
        for work in self._scratch.values():
            if work is not None and work.exists():
                self.store.discard(work)
        self._scratch.clear()
        self._probes.clear()
