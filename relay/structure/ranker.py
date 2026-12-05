"""The candidate ranker phi(x, a): how likely is candidate a to end in an installed repair?

Features are computed from what the ledger stores for a trial at the moment it
was chosen (the evidence x and the candidate a), so the same function scores a
candidate during an investigation and rebuilds its features when the ranker is
refit.  The model is a regularized logistic regression: the ledger of a round
holds tens of trials, not thousands.

Only tested candidates have labels.  A ranker that always tested its own top
choice would never learn about the candidates it ranks low, so
:func:`choose` tests the top-ranked candidate and, with probability epsilon,
draws uniformly from the rest instead.

Before it has been fit (or when the ledger holds one class only) the ranker
gives no score and candidates keep the order the proposer wrote them in.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from relay.ledger.record import Evidence, Record
from relay.structure.candidate import OPERATIONS, Candidate

SYMPTOMS = ("collision/planned", "collision/tracking", "collision/unseen", "off_road/planned",
            "off_road/tracking", "timeout", "error")
_GEOMETRY = ("clearance_m", "plan_clearance_m", "edge_margin_m", "lane_offset_m")
_TRACKING = ("heading_error_deg", "across_error_m", "along_error_m")


def _latest_trace(evidence: Evidence) -> Mapping[str, Any]:
    traces = [i for i in evidence.items if i.kind == "trace"]
    return traces[-1].data.get("summary", {}) if traces else {}


def features(evidence: Evidence, candidate: Candidate, order: int = 0, pool: int = 1,
             play_support: float = 0.0) -> Dict[str, float]:
    """Named features of (x, a).  ``order`` is the candidate's place in the proposer's own list."""
    trace = _latest_trace(evidence)
    symptom = str(trace.get("symptom", ""))
    earlier = [i.data for i in evidence.items if i.kind == "trial"]
    pred = candidate.prediction
    f: Dict[str, float] = {"bias": 1.0}
    for op in OPERATIONS:
        f[f"op={op}"] = float(candidate.operation == op)
    for s in SYMPTOMS:
        f[f"symptom={s}"] = float(symptom == s)
    planned, tracking = symptom.endswith("/planned"), symptom.endswith("/tracking")
    quantity = pred.quantity if pred else ""
    f["pred_geometry"] = float(quantity in _GEOMETRY)
    f["pred_tracking"] = float(quantity in _TRACKING)
    f["pred_matches_symptom"] = float((planned and quantity in _GEOMETRY) or (tracking and quantity in _TRACKING))
    f["pred_has_margin"] = float(bool(pred and pred.by > 0.0))
    f["touches_failing_step"] = float(bool(candidate.step) and candidate.step == trace.get("last_step"))
    f["pred_at_failing_step"] = float(bool(pred and pred.where) and
                                      pred.where.partition(":")[0] == trace.get("last_step"))
    f["guard_on_planned"] = float(candidate.operation == "guard" and planned)
    f["param_on_tracking"] = float(candidate.operation == "param" and tracking)
    size = 0.0
    if candidate.operation == "param":
        size = float(len(candidate.change.get("set", {})))
    elif candidate.operation in ("guard", "step", "new"):
        size = math.log1p(len(str(candidate.change.get("source", "")).splitlines()))
    f["change_size"] = size
    f["order"] = order / max(pool - 1, 1)
    f["first"] = float(order == 0)
    f["play_support"] = float(play_support)
    f["trials_so_far"] = float(len(earlier))
    f["refuted_so_far"] = float(sum(e.get("kind") == "refuted" for e in earlier))
    f["partial_so_far"] = float(sum(bool(e.get("partial")) for e in earlier))
    f["same_op_refuted"] = float(any(e.get("kind") == "refuted" and e.get("operation") == candidate.operation
                                     for e in earlier))
    f["max_heading_error"] = min(float(trace.get("max_heading_error_deg") or 0.0), 45.0) / 45.0
    f["max_across_error"] = min(float(trace.get("max_across_error_m") or 0.0), 3.0) / 3.0
    return f


FEATURE_NAMES = tuple(features(Evidence(), Candidate("x", "range", "v0000")))


@dataclass
class Scored:
    candidate: Candidate
    order: int                       # place in the proposer's list
    score: Optional[float]           # P(install), None before the ranker is fit
    support: float = 0.0             # play support that went into the score


@dataclass
class Ranker:
    weights: Optional[np.ndarray] = None
    mean: Optional[np.ndarray] = None
    scale: Optional[np.ndarray] = None
    n: int = 0                       # trials it was fit on
    positives: int = 0
    l2: float = 1.0

    @property
    def fitted(self) -> bool:
        return self.weights is not None

    def _vector(self, f: Mapping[str, float]) -> np.ndarray:
        return np.array([f[k] for k in FEATURE_NAMES], dtype=np.float64)

    def score(self, evidence: Evidence, candidate: Candidate, order: int = 0, pool: int = 1,
              play_support: float = 0.0) -> Optional[float]:
        if not self.fitted:
            return None
        x = (self._vector(features(evidence, candidate, order, pool, play_support)) - self.mean) / self.scale
        return float(1.0 / (1.0 + math.exp(-float(np.clip(x @ self.weights, -30, 30)))))

    def rank(self, evidence: Evidence, candidates: Sequence[Tuple[Candidate, int]], pool: Optional[int] = None,
             support: Optional[Mapping[int, float]] = None) -> List[Scored]:
        """Order ``(candidate, proposer order)`` pairs, best first."""
        pool = pool or max(len(candidates), 1)
        support = support or {}
        out = [Scored(c, o, self.score(evidence, c, o, pool, support.get(o, 0.0)), support.get(o, 0.0))
               for c, o in candidates]
        if self.fitted:
            out.sort(key=lambda s: (-s.score, s.order))
        else:
            out.sort(key=lambda s: (-s.support, s.order))     # a matching play moves a candidate up
        return out

    # -- fitting -------------------------------------------------------------------
    @classmethod
    def fit(cls, records: Sequence[Record], l2: float = 1.0, min_records: int = 8) -> "Ranker":
        """Refit from the tested trials of a ledger (label: the trial ended in an installation)."""
        rows, labels = [], []
        for r in records:
            if r.outcome is None:
                continue
            t = r.trial
            rows.append([features(r.evidence, t.candidate, t.order, t.pool, t.support)[k] for k in FEATURE_NAMES])
            labels.append(float(r.outcome.installed))
        n, pos = len(labels), int(sum(labels))
        if n < min_records or pos == 0 or pos == n:
            return cls(n=n, positives=pos, l2=l2)
        X, y = np.array(rows), np.array(labels)
        mean, scale = X.mean(axis=0), X.std(axis=0)
        mean[0], scale[0] = 0.0, 1.0                         # the bias column
        scale[scale < 1e-9] = 1.0
        Z = (X - mean) / scale
        w = np.zeros(Z.shape[1])
        penalty = np.full(Z.shape[1], l2)
        penalty[0] = 0.0
        for _ in range(100):                                 # Newton's method on the penalized log-likelihood
            p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))
            grad = Z.T @ (p - y) + penalty * w
            hess = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(penalty + 1e-6)
            step = np.linalg.solve(hess, grad)
            w -= step
            if float(np.abs(step).max()) < 1e-8:
                break
        return cls(weights=w, mean=mean, scale=scale, n=n, positives=pos, l2=l2)

    # -- persistence ---------------------------------------------------------------
    def to_json(self) -> Dict[str, Any]:
        arr = lambda a: None if a is None else [float(v) for v in a]
        return {"features": list(FEATURE_NAMES), "weights": arr(self.weights), "mean": arr(self.mean),
                "scale": arr(self.scale), "n": self.n, "positives": self.positives, "l2": self.l2}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Ranker":
        if data.get("weights") is not None and tuple(data["features"]) != FEATURE_NAMES:
            raise ValueError("ranker was saved with a different feature set")
        arr = lambda a: None if a is None else np.array(a, dtype=np.float64)
        return cls(arr(data.get("weights")), arr(data.get("mean")), arr(data.get("scale")),
                   int(data.get("n", 0)), int(data.get("positives", 0)), float(data.get("l2", 1.0)))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> "Ranker":
        return cls.from_json(json.loads(Path(path).read_text()))


def choose(ranked: Sequence[Scored], epsilon: float, rng: random.Random) -> Tuple[Scored, int, bool]:
    """Pick the next trial: ``(candidate, its rank, whether it was an exploration draw)``."""
    if not ranked:
        raise ValueError("no candidates to choose from")
    if len(ranked) > 1 and rng.random() < epsilon:
        k = rng.randrange(1, len(ranked))
        return ranked[k], k, True
    return ranked[0], 0, False
