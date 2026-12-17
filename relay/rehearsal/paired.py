"""Paired rehearsal: the current library and the candidate on the same cases and seeds.

Both sides run the identical task list, so each rollout of the candidate has a
partner of the current library that differs only in the library: the same
case, the same start perturbation and the same normalized argument draw (mapped
into each side's own range).  Even seeds draw arguments the way System 2 tends
to (``proposal``), odd seeds uniformly in the range, so a candidate is tested
where it will usually be used and at the edges of what it authorizes.
"""
from __future__ import annotations

from dataclasses import replace, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from relay.sim.cases import Case
from relay.sim.runner import Result, Runner, Stats, Task


def tasks_for(cases: Sequence[Case], seeds: Sequence[int],
              measures: Sequence[Tuple[str, str]] = (), box=None) -> List[Task]:
    return [Task(c, s, "onboard" if s % 2 == 0 else "uniform", tuple(measures), box)
            for c in cases for s in seeds]


@dataclass
class Side:
    target: List[Result]
    regression: List[Result]

    @property
    def target_stats(self) -> Stats:
        return Stats.of(self.target)

    @property
    def regression_stats(self) -> Stats:
        return Stats.of(self.regression)


@dataclass
class Paired:
    current: Side
    candidate: Side
    rollouts: int

    def deltas(self) -> Dict[str, float]:
        """Candidate minus current: the quantities of the install rule."""
        ct, cr = self.current.target_stats, self.current.regression_stats
        nt, nr = self.candidate.target_stats, self.candidate.regression_stats
        # costs are compared where behaviour is supposed to stay the same: on the regression cases
        base, cand = (cr, nr) if nr.n else (ct, nt)
        dc1 = 0.0
        if base.triggers_per_km is not None and cand.triggers_per_km is not None:
            dc1 = cand.triggers_per_km - base.triggers_per_km
        return {"dS_tgt": nt.success - ct.success, "dS_reg": nr.success - cr.success if nr.n else 0.0,
                "dc1": dc1, "dc2": cand.recovery_time_s - base.recovery_time_s,
                "d_unsafe_tgt": nt.unsafe - ct.unsafe, "d_unsafe_reg": nr.unsafe - cr.unsafe if nr.n else 0.0,
                "S_tgt": nt.success, "S_reg": nr.success if nr.n else 1.0}


def rehearse(runner: Runner, current: Path, candidate: Path, target: Sequence[Case], regression: Sequence[Case],
             seeds: Sequence[int], regression_seeds: Optional[Sequence[int]] = None,
             measures: Sequence[Tuple[str, str]] = (),
             candidate_target: Optional[Sequence[Case]] = None) -> Paired:
    """Run both libraries on the target and regression cases under the same seeds.

    ``candidate_target`` replaces the target cases on the candidate's side when
    the candidate answers the same scenes with another primitive (a newly
    added one); it must list the same scenes in the same order.
    """
    from relay.sim.runner import DECLINES

    r_tasks = tasks_for(regression, regression_seeds if regression_seeds is not None else seeds)
    sides = []
    for lib, cases in ((current, target), (candidate, candidate_target or target)):
        t_tasks = tasks_for(cases, seeds, measures)
        results = runner.run(lib, t_tasks + r_tasks)
        sides.append(Side(results[:len(t_tasks)], results[len(t_tasks):]))
    if candidate_target:
        # A new primitive that declines (or that the verifier rejects) hands the step back
        # to routing, which in these scenes chose the original primitive: the rollout is the
        # current side's rollout of the same seed, not a decline credit.
        cur, cand = sides
        merged = [c if c.status not in DECLINES else replace(o, measures={**o.measures, **{
                      k: v for k, v in c.measures.items() if v is not None}})
                  for o, c in zip(cur.target, cand.target)]
        sides[1] = Side(merged, cand.regression)
    return Paired(sides[0], sides[1], rollouts=sum(len(s.target) + len(s.regression) for s in sides))
