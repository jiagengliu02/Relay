"""The install rule and the prediction check.

A candidate is installed when its prediction holds and (eq. install)

    dS_tgt > 0,    dS_reg >= -delta_S,    dc_j <= delta_c_j  (j = 1, 2)

with ``d`` = candidate minus current on the paired rehearsal.  A range-only
candidate carries no prediction and is judged on the rule alone.  What does
not get installed is still a result:

* prediction failed                       -> ``refuted`` (even if the target improved:
                                             the gain is unexplained)
* prediction held, rule failed            -> ``confirmed_insufficient``
* no prediction, rule failed              -> ``rejected``
* prediction could not be measured        -> ``rejected`` (no evidence either way: the candidate is not
                                             installed, and its cause is not ruled out)

The prediction is checked on the target rollouts: the named quantity is read on
each pair of traces (current, candidate) and the mean change must have the
predicted direction and size.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from relay.rehearsal.paired import Paired
from relay.sim.runner import measure_key
from relay.structure.candidate import Candidate, Prediction


@dataclass(frozen=True)
class Thresholds:
    delta_S: float = 0.05            # tolerated loss of regression success
    delta_c1: float = 0.2            # tolerated extra recovery triggers per km
    delta_c2: float = 2.0            # tolerated extra recovery time, s


@dataclass
class Verdict:
    kind: str                        # installed | confirmed_insufficient | refuted | rejected
    prediction_held: Optional[bool]
    metrics: Dict[str, float]
    checks: Dict[str, bool] = field(default_factory=dict)
    note: str = ""

    @property
    def installed(self) -> bool:
        return self.kind == "installed"


def measures_of(candidate: Candidate) -> List[Tuple[str, str]]:
    p = candidate.prediction
    return [] if p is None else [(p.quantity, p.where)]


def check_prediction(prediction: Prediction, paired: Paired) -> Tuple[Optional[bool], Dict[str, float], str]:
    """``(held, {"before", "after"}, note)`` on the target rollouts; ``held`` is None when it cannot be measured."""
    key = measure_key(prediction.quantity, prediction.where)
    before = [r.measures.get(key) for r in paired.current.target]
    after = [r.measures.get(key) for r in paired.candidate.target]
    pairs = [(b, a) for b, a in zip(before, after) if b is not None and a is not None]
    if pairs:
        b = sum(p[0] for p in pairs) / len(pairs)
        a = sum(p[1] for p in pairs) / len(pairs)
    else:
        bs, as_ = [v for v in before if v is not None], [v for v in after if v is not None]
        if not bs or not as_:
            where = prediction.where or "the maneuver"
            return None, {}, f"{prediction.quantity} at {where} could not be measured on both sides"
        b, a = sum(bs) / len(bs), sum(as_) / len(as_)
    return prediction.holds(b, a), {"before": b, "after": a}, ""


def judge(candidate: Candidate, paired: Paired, thresholds: Thresholds = Thresholds()) -> Verdict:
    m = paired.deltas()
    checks = {"target": m["dS_tgt"] > 1e-9, "regression": m["dS_reg"] >= -thresholds.delta_S - 1e-9,
              "c1": m["dc1"] <= thresholds.delta_c1 + 1e-9, "c2": m["dc2"] <= thresholds.delta_c2 + 1e-9}
    rule = all(checks.values())
    held, note = None, ""
    if candidate.prediction is not None:
        held, values, note = check_prediction(candidate.prediction, paired)
        m.update({f"prediction_{k}": v for k, v in values.items()})
    metrics = {k: (round(v, 4) if isinstance(v, float) and math.isfinite(v) else v) for k, v in m.items()}
    if held is False:
        kind = "refuted"
    elif held is None and candidate.prediction is not None:
        kind = "rejected"
    elif rule:
        kind = "installed"
    else:
        kind = "confirmed_insufficient" if held else "rejected"
    return Verdict(kind, held, metrics, checks, note)
