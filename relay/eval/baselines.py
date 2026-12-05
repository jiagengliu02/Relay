"""Reference repairers for the restored-vehicle comparison.

Each one is a :class:`Repairer` with one of its three parts replaced, so it
runs through the same investigation loop, proposer, tools, budget and seeds as
the repairer it is compared with.

``RetrievalRepairer``
    reads the same raw ledger as the learned repairer but learns nothing from
    it: no plays, no fitted ranker, the initial range policy.  For a failure it
    retrieves the most similar past trials; they are shown to the proposer as
    text and they order the candidates (similarity-weighted install rate of
    the nearest trials).  This isolates what plays, ranker and range policy add
    over having the ledger at hand.

``with_hand_range``
    keeps the repairer's plays and ranker and leaves every range as written in
    the primitive file (no refinement).

``with_model_range``
    keeps the plays and ranker and lets the coding model write the range: it
    sees the source, the envelope and the rollouts under the current range, as
    often as the range policy would be allowed to move.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from relay.ledger.record import Evidence, Record
from relay.range.env import RangeEnv, RangeResult
from relay.range.policy import RangePolicy
from relay.repairer.plays import PlayBook
from relay.repairer.repairer import Repairer
from relay.structure import edits
from relay.structure.candidate import Candidate
from relay.structure.ranker import FEATURE_NAMES, Ranker, Scored, features

# features that describe the situation and the candidate, not how the candidate came to be listed
_RETRIEVAL_FEATURES = tuple(n for n in FEATURE_NAMES if n not in ("bias", "order", "first", "play_support"))


def _vector(evidence: Evidence, candidate: Candidate) -> np.ndarray:
    f = features(evidence, candidate)
    return np.array([f[n] for n in _RETRIEVAL_FEATURES], dtype=np.float64)


@dataclass
class RetrievalRepairer(Repairer):
    """A fixed procedure over the raw ledger (nothing fitted)."""

    records: List[Record] = field(default_factory=list)
    k: int = 5
    shown: int = 6                       # past trials quoted to the proposer

    @classmethod
    def from_ledger(cls, records: Sequence[Record], seed: int = 0, k: int = 5, shown: int = 6) -> "RetrievalRepairer":
        records = [r for r in records if r.outcome is not None]
        rounds = [r.round for r in records]
        return cls(PlayBook(), Ranker(), RangePolicy(seed=seed), (max(rounds) + 1) if rounds else 0,
                   {"seed": seed, "kind": "retrieval", "records": len(records)}, records, k, shown)

    @property
    def name(self) -> str:
        return f"retrieval@{self.index:04d}"

    def __post_init__(self) -> None:
        self._x = (np.stack([_vector(r.evidence, r.trial.candidate) for r in self.records])
                   if self.records else np.zeros((0, len(_RETRIEVAL_FEATURES))))
        self._y = np.array([float(r.outcome.installed) for r in self.records])
        self._scale = np.where(self._x.std(axis=0) > 1e-9, self._x.std(axis=0), 1.0) if len(self._x) else 1.0

    def investigate(self, failure, probe) -> list:
        return []                                             # no plays

    def _nearest(self, evidence: Evidence, candidate: Candidate) -> Tuple[np.ndarray, np.ndarray]:
        d = np.linalg.norm((self._x - _vector(evidence, candidate)) / self._scale, axis=1)
        idx = np.argsort(d, kind="stable")[: self.k]
        return idx, d[idx]

    def rank(self, evidence, candidates, findings):
        out = []
        for cand, order in candidates:
            score = None
            if len(self._x):
                idx, d = self._nearest(evidence, cand)
                w = 1.0 / (1.0 + d)
                score = float((w * self._y[idx]).sum() / w.sum())
            out.append(Scored(cand, order, score, 0.0))
        out.sort(key=lambda s: (-(s.score if s.score is not None else 0.0), s.order))
        return out

    def brief(self, failure, ledger) -> str:
        """Past trials on the most similar failures, quoted as they were recorded."""
        def closeness(r: Record) -> Tuple[int, int]:
            return (int(r.failure.primitive == failure.primitive) + int(r.failure.symptom == failure.symptom),
                    int(r.outcome.installed))

        near = [r for r in sorted(self.records, key=closeness, reverse=True) if closeness(r)[0] > 0][: self.shown]
        if not near:
            return ""
        rows = []
        for r in near:
            held = {True: "prediction held", False: "prediction failed", None: "no prediction"}[r.outcome.prediction_held]
            rows.append(f"- [{r.failure.primitive} / {r.failure.symptom}] {edits.describe(r.trial.candidate)} "
                        f"-> {r.outcome.kind} ({held})")
        return "# Earlier trials on similar failures (retrieved from the ledger)\n" + "\n".join(rows)

    def save(self, directory):
        raise NotImplementedError("the retrieval baseline is rebuilt from the ledger, not saved")


class _RangeVariant(Repairer):
    """A repairer whose range refinement is replaced; everything else is the wrapped repairer's."""

    label = ""

    def __init__(self, inner: Repairer) -> None:
        super().__init__(inner.plays, inner.ranker, inner.policy, inner.index, dict(inner.meta, range=self.label))
        self.inner = inner

    @property
    def name(self) -> str:
        return f"{self.inner.name}+{self.label}"

    def investigate(self, failure, probe) -> list:
        return self.inner.investigate(failure, probe)

    def rank(self, evidence, candidates, findings):
        return self.inner.rank(evidence, candidates, findings)

    def brief(self, failure, ledger) -> str:
        return self.inner.brief(failure, ledger)


class _HandRange(_RangeVariant):
    label = "hand-range"

    def refine(self, env: RangeEnv, seed: int = 0) -> RangeResult:
        env.reset()                                           # the written range, evaluated once
        env.done = True
        return env.result()


class _ModelRange(_RangeVariant):
    label = "model-range"

    def __init__(self, inner: Repairer, proposer: Any, calls: Optional[int] = None) -> None:
        super().__init__(inner)
        if not hasattr(proposer, "propose_range"):
            raise TypeError(f"{type(proposer).__name__} cannot propose ranges")
        self.proposer, self.calls = proposer, calls

    def refine(self, env: RangeEnv, seed: int = 0) -> RangeResult:
        env.reset()
        source = edits.source_of(env.library, env.primitive.name)
        envelope = {a.name: list(a.envelope) for a in env.args}
        for _ in range(self.calls if self.calls is not None else env.cfg.K):
            if env.done:
                break
            ev = env.current
            stats = {**ev.to_json(), "target_outcomes": _outcomes(ev.target), "regression_outcomes": _outcomes(ev.regression),
                     "failures_by_third_and_corr": {k: [round(float(v), 3) for v in row] for k, row in ev.where.items()}}
            box = self.proposer.propose_range(env.primitive.name, source, ev.box, envelope, stats)
            same = all(math.isclose(box.get(n, ev.box[n])[0], ev.box[n][0], abs_tol=1e-6) and
                       math.isclose(box.get(n, ev.box[n])[1], ev.box[n][1], abs_tol=1e-6) for n in ev.box)
            if same:                                          # the model keeps the range: it is done
                break
            env.jump(box)
        env.done = True
        return env.result()


def _outcomes(stats) -> Dict[str, float]:
    return {"n": stats.n, "success": round(stats.success, 3), "unsafe": round(stats.unsafe, 3)}


def with_hand_range(repairer: Repairer) -> Repairer:
    return _HandRange(repairer)


def with_model_range(repairer: Repairer, proposer: Any, calls: Optional[int] = None) -> Repairer:
    return _ModelRange(repairer, proposer, calls)
