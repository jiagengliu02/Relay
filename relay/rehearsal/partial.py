"""Partial repairs: an edit that removes one cause and exposes the next.

A candidate that is not installed can still have corrected part of the
failure.  We call it partial when its prediction held, it did no harm on the
regression cases, the target still fails, and the failure *moved*: the target
rollouts now fail later, in a different step or with a different symptom.
Such an edit stays on the scratch copy; the partially repaired vehicle is run
again on the original scene and that trace is added to the evidence, so the
next candidates are ranked, and applied, on top of it.
"""
from __future__ import annotations

from collections import Counter
from typing import List, Optional, Tuple

from relay.rehearsal.gate import Verdict
from relay.rehearsal.paired import Paired
from relay.sim.runner import Result

MOVED_LATER_S = 1.0              # the mean time of failure must grow by this much to count as "later"


def _where(results: List[Result]) -> Tuple[Optional[Tuple[str, str]], float]:
    failed = [r for r in results if r.failed]
    if not failed:
        return None, 0.0
    place = Counter((r.symptom, r.last_step) for r in failed).most_common(1)[0][0]
    return place, sum(r.duration_s for r in failed) / len(failed)


def is_partial(verdict: Verdict, paired: Paired) -> bool:
    if verdict.installed or verdict.prediction_held is not True:
        return False
    if not (verdict.checks.get("regression") and verdict.checks.get("c1") and verdict.checks.get("c2")):
        return False
    if verdict.metrics.get("dS_tgt", 0.0) < -1e-9:
        return False
    before, t_before = _where(paired.current.target)
    after, t_after = _where(paired.candidate.target)
    if before is None or after is None:
        return False
    return after != before or t_after - t_before >= MOVED_LATER_S
