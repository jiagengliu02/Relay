"""One round of Relay.

    failures of the installed library on the improvement cases
      -> clusters (primitive, symptom)
      -> one investigation per failure (structure evolution, range evolution, paired rehearsal)
      -> every trial in the ledger
      -> refit: I_{t+1} = U(L_t)

The round leaves two things behind: a library (possibly several versions
newer), which belongs to the vehicle, and a repairer, which carries what was
learned to the next failure.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from relay.loop.context import Context
from relay.loop.investigate import Investigation, investigate
from relay.repairer.refit import refit
from relay.repairer.repairer import Repairer
from relay.sim.runner import Task
from relay.structure.cluster import cluster, collect


@dataclass
class RoundReport:
    round: int
    library_before: str
    library_after: str = ""
    failures: int = 0
    clusters: List[Dict[str, Any]] = field(default_factory=list)
    investigations: List[Investigation] = field(default_factory=list)
    resolved_by_earlier_install: List[str] = field(default_factory=list)
    not_implicated: List[str] = field(default_factory=list)    # proxy failures left alone (targets=implicated)
    rollouts: int = 0
    repairer: str = ""

    def to_json(self) -> Dict[str, Any]:
        out = dict(vars(self))
        out["investigations"] = [i.to_json() for i in self.investigations]
        return out


def run_round(ctx: Context, repairer: Repairer, t: int, *, max_failures: Optional[int] = None,
              do_refit: bool = True, log=print) -> tuple:
    """Run round ``t`` with ``repairer`` (= I_t); returns ``(report, I_{t+1})``."""
    store, runner = ctx.store, ctx.runner
    rollouts0 = runner.rollouts
    report = RoundReport(t, store.head)
    failures, _passing = collect(runner, store.path(), [ctx.routed(c) for c in ctx.pool])
    if ctx.cfg.targets == "implicated":
        skipped = [f.case.id for f in failures if not f.case.implicated]
        failures = [f for f in failures if f.case.implicated]
        report.not_implicated = skipped
        log(f"[round {t}] {len(skipped)} proxy failures not implicated by a real failure are left alone")
    if ctx.cfg.target_regex:
        import re

        keep = re.compile(ctx.cfg.target_regex)
        outside = [f.case.id for f in failures if not keep.search(f.case.episode)]
        failures = [f for f in failures if keep.search(f.case.episode)]
        report.not_implicated += outside
        log(f"[round {t}] {len(outside)} proxy failures outside --target-regex {ctx.cfg.target_regex!r} are left alone")
    clusters = cluster(failures)
    report.failures = len(failures)
    report.clusters = [{"primitive": c.primitive, "symptom": c.symptom, "size": len(c.members)} for c in clusters]
    log(f"[round {t}] library {store.head}: {len(failures)} failures in {len(clusters)} clusters")

    done = 0
    for cl in clusters:
        for fc in cl.members:
            if max_failures is not None and done >= max_failures:
                break
            if store.head != report.library_before:        # an earlier install may already cover this one
                again = runner.run(store.path(), [Task(ctx.routed(fc.case), 0, "default")])[0]
                if not again.failed:
                    report.resolved_by_earlier_install.append(fc.case.id)
                    continue
            inv = investigate(ctx, repairer, fc, t)
            report.investigations.append(inv)
            done += 1
            log(f"[round {t}] {fc.case.id} ({cl.symptom}): {', '.join(inv.outcomes) or 'no trial'}"
                + (f" -> {inv.installed}" if inv.installed else ""))

    report.library_after = store.head
    nxt = repairer
    if do_refit:
        nxt = refit(ctx, t, previous=repairer, seed=ctx.cfg.seed)
        ctx.cleanup()
        report.repairer = nxt.name
        log(f"[round {t}] refit -> {nxt.name}: ranker n={nxt.ranker.n} fitted={nxt.ranker.fitted}, "
            f"{len(nxt.plays)} plays, range policy updates={nxt.policy.updates}")
    report.rollouts = runner.rollouts - rollouts0
    return report, nxt


def save_report(report: RoundReport, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_json(), indent=1, default=str) + "\n")
