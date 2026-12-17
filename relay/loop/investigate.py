"""One investigation: a failure, a budget of B trials, at most one installed repair.

    trace the failure under the installed library            -> evidence x
    run the repairer's matching plays on the trace           -> findings (queries join x)
    ask the proposer for candidates                           -> the open pool
    repeat up to B times:
        rank the open candidates on x, pick (epsilon-greedy)
        ledger.choose(g, x, a)                                  x is frozen here
        apply the candidate to a scratch copy
        refine its argument range                             -> range collapse ends the trial
        paired rehearsal against the installed library
        install rule + prediction check                       -> installed: done
        partial: keep the copy, trace it, add the trace to x
        refuted: exclude the cause, ask the proposer again
        ledger.close(trial, y)

Nothing but an installation changes the library: every other trial ends with
its scratch copy discarded (or carried forward as the working copy of a
partial repair, which is discarded when the budget runs out).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from relay.ledger.record import Evidence, EvidenceItem, Outcome, Trial
from relay.library.store import load_library, write_ranges
from relay.loop.context import REHEARSAL_SEED0, Context
from relay.range.env import RangeEnv
from relay.rehearsal.gate import judge, measures_of
from relay.rehearsal.paired import rehearse
from relay.rehearsal.partial import is_partial
from relay.repairer.repairer import Repairer
from relay.structure import edits
from relay.structure.candidate import Candidate
from relay.structure.cluster import FailureCase
from relay.structure.probe import Probe
from relay.structure.proposer import Request
from relay.structure.ranker import choose
from relay.structure.situation import describe


@dataclass
class Investigation:
    failure: str
    trials: List[str] = field(default_factory=list)
    outcomes: List[str] = field(default_factory=list)
    installed: Optional[str] = None          # the library version the repair became
    rollouts: int = 0
    proposals: int = 0
    note: str = ""

    def to_json(self) -> Dict:
        return dict(vars(self))


def _trace_item(probe: Probe, case) -> EvidenceItem:
    item = probe.trace_item()
    return EvidenceItem(item.kind, item.ref, {**item.data, "case": case.to_json()})


def investigate(ctx: Context, repairer: Repairer, fc: FailureCase, t: int,
                rng: Optional[random.Random] = None) -> Investigation:
    """Investigate one failure in round ``t`` with repairer I_t; every trial goes to the ledger."""
    cfg, store, runner = ctx.cfg, ctx.store, ctx.runner
    rng = rng or random.Random(f"{cfg.seed}|{t}|{fc.case.id}")
    case, failure = fc.case, fc.failure
    base = store.head
    base_dir = store.path(base)
    out = Investigation(failure.id)
    rollouts0 = runner.rollouts

    probe = Probe(runner.trace(base_dir, case), base_dir)
    x = Evidence((_trace_item(probe, case),))
    findings = repairer.investigate(failure, probe)
    x = x.plus(*probe.take_queries())

    pool: List[Tuple[Candidate, int]] = []
    excluded: List[str] = []
    kept: List[Candidate] = []               # partial repairs on the working copy, in order
    work: Optional[Path] = None              # the working copy itself
    asked = 0

    def ask() -> None:
        nonlocal x, asked
        asked += 1
        out.proposals += 1
        request = Request(failure, probe, work or base_dir, base, x, findings, tuple(excluded), cfg.candidates,
                          repairer.brief(failure, ctx.ledger), describe(case))
        proposal = ctx.proposer.propose(request)
        x = x.plus(*probe.take_queries())
        known = {edits.to_json(c) for c, _ in pool} | {edits.to_json(c) for c in tried}
        start = 1 + max([o for _, o in pool] + [-1] + orders_used)
        for k, cand in enumerate(c for c in proposal.candidates if edits.to_json(c) not in known):
            pool.append((cand, start + k))
            orders_used.append(start + k)

    tried: List[Candidate] = []
    orders_used: List[int] = []
    ask()

    for index in range(cfg.budget):
        if work is not None:                 # only candidates that still apply on top of the partial repair
            pool[:] = [(c, o) for c, o in pool if edits.check(c, work) is None]
        if not pool and asked <= cfg.reproposals:
            ask()
        if not pool:
            out.note = "no candidates left"
            break

        ranked = repairer.rank(x, pool, findings)
        pick, rank, explored = choose(ranked, cfg.epsilon, rng)
        cand = pick.candidate
        trial = Trial(cand, index=index, rank=rank, pool=len(pool), score=pick.score, explored=explored,
                      order=pick.order, support=pick.support)
        tid = ctx.ledger.choose(failure, x, trial, round=t)
        out.trials.append(tid)
        pool[:] = [(c, o) for c, o in pool if c is not cand]
        tried.append(cand)

        before = runner.rollouts
        scratch = store.scratch(base)
        for earlier in kept:
            edits.apply(earlier, scratch)
        lib = edits.apply(cand, scratch)
        run_case = replace(case, primitive=cand.primitive) if cand.operation == "new" else case
        regression = ctx.regression_for(case, base_dir)

        # ---- range evolution: the candidate is not rehearsed under its parent's bounds
        prim = lib[run_case.primitive]
        env = RangeEnv(runner, scratch, prim, lib.range_of(prim.name), [run_case],
                       regression if run_case.primitive == case.primitive else [], cfg.range)
        refined = repairer.refine(env, seed=rng.randrange(1 << 30))
        collapse_note = ""
        if refined.collapsed and cand.operation != "range":
            # A structural change is still judged on its own: no refined range qualified, so it is
            # rehearsed under the ranges it inherited, and its prediction is tested as usual.
            collapse_note = (f"range refinement collapsed (best target success "
                             f"{max(e.target.success for e in refined.visited):.2f}); rehearsed at the inherited ranges")
            refined = replace(refined, box={})
        if refined.collapsed and cand.operation == "range":
            y = Outcome("range_collapse", rollouts=runner.rollouts - before,
                        note=f"no range reached target success {cfg.range.tau_S:g} with W >= {cfg.range.w_min:g}",
                        metrics={"best_S_tgt": max(e.target.success for e in refined.visited)})
            store.discard(scratch)
        else:
            if refined.box:
                ranges = {k: dict(v) for k, v in lib.ranges.items()}
                ranges.setdefault(prim.name, {}).update({k: [float(v[0]), float(v[1])]
                                                         for k, v in refined.box.items()})
                write_ranges(scratch, ranges)
            # ---- paired rehearsal and the install rule
            paired = rehearse(runner, base_dir, scratch, [case], regression,
                              seeds=range(REHEARSAL_SEED0, REHEARSAL_SEED0 + cfg.target_seeds),
                              regression_seeds=range(REHEARSAL_SEED0, REHEARSAL_SEED0 + cfg.regression_seeds),
                              measures=measures_of(cand), candidate_target=[run_case])
            verdict = judge(cand, paired, cfg.thresholds)
            partial = is_partial(verdict, paired)
            box = {k: [round(v[0], 4), round(v[1], 4)] for k, v in refined.box.items()}
            if verdict.installed:
                version = store.install(scratch, trial=tid, note=edits.describe(cand))
                store.discard(scratch)
                if cand.operation == "new":
                    ctx.set_route(case, cand.primitive)
                y = Outcome("installed", verdict.prediction_held, ranges=box, metrics=verdict.metrics,
                            rollouts=runner.rollouts - before, version=version, note=collapse_note)
                out.installed = version
            else:
                y = Outcome(verdict.kind, verdict.prediction_held, partial=partial, ranges=box,
                            metrics=verdict.metrics, rollouts=runner.rollouts - before,
                            note="; ".join(n for n in (collapse_note, verdict.note) if n))
                if partial:
                    if work is not None:
                        store.discard(work)
                    work = scratch
                    kept.append(cand)
                else:
                    store.discard(scratch)

        ctx.ledger.close(tid, y)
        out.outcomes.append(y.kind + ("+partial" if y.partial else ""))
        if y.installed:
            break
        item = EvidenceItem("trial", tid, {"describe": edits.describe(cand), "operation": cand.operation,
                                           "kind": y.kind, "prediction_held": y.prediction_held,
                                           "partial": y.partial, "metrics": dict(y.metrics),
                                           "candidate": cand.to_json()})
        x = x.plus(item)
        if y.partial:                        # read the partially repaired vehicle on the original scene
            probe = Probe(runner.trace(work, run_case), work, label=f"after {tid}")
            x = x.plus(_trace_item(probe, run_case))
            findings = repairer.investigate(failure, probe)
            x = x.plus(*probe.take_queries())
        if y.kind == "refuted" and cand.rationale:
            excluded.append(cand.rationale)
        if (y.kind == "refuted" or y.partial) and asked <= cfg.reproposals and index + 1 < cfg.budget:
            ask()                            # back to diagnosis with what this trial showed

    if work is not None:
        store.discard(work)
    out.rollouts = runner.rollouts - rollouts0
    return out
