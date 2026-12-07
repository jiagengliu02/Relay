"""Following a decision into the next generation: do an experienced repairer's trials teach a successor more?

Let A be a shared starting ledger and D a set of fresh failures.  A collector
I investigates every failure of D (from a restored v0000, with the usual budget),
which adds its trials L_D(I) to a private copy of A.  The collector is then
discarded and a child is fitted from scratch on what it left behind:

    I_child(I) = U(A + L_D(I)).

Two collectors do not run the same number of trials (one that repairs early
stops early), so both ledgers are cut to the smaller count before fitting.
The children are compared on a third set of failures with the restored-vehicle
comparison.  A gain of the experienced collector's child means its choices
produced evidence a successor can learn from, not only repairs.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from relay.eval.restored import Attempt, Comparison, attempt, compare
from relay.ledger.ledger import Ledger
from relay.library.store import LibraryStore
from relay.loop.context import Context, LoopConfig
from relay.repairer.refit import refit
from relay.repairer.repairer import Repairer
from relay.sim.cases import Case
from relay.sim.runner import Runner
from relay.structure.cluster import collect
from relay.structure.proposer import Proposer


@dataclass
class ChildResult:
    shared_trials: int                               # |A|
    collected: Dict[str, int]                        # trials each collector ran on D
    used: int                                        # trials of D each child was fitted on
    children: Dict[str, Repairer]
    collection: Dict[str, List[Attempt]]
    comparison: Optional[Comparison] = None

    def to_json(self) -> Dict[str, Any]:
        return {"shared_trials": self.shared_trials, "collected": self.collected, "used": self.used,
                "children": {k: v.meta for k, v in self.children.items()},
                "collection": {k: [a.to_json() for a in v] for k, v in self.collection.items()},
                "comparison": self.comparison.to_json() if self.comparison else None}


def collect_on(collector: Repairer, fresh: Sequence[Case], ledger: Ledger, *, t: int, base: Path, runner: Runner,
               proposer: Proposer, pool: Sequence[Case], cfg: LoopConfig, workdir: Path) -> List[Attempt]:
    """Let ``collector`` investigate the failures of v0000 among ``fresh``; its trials are appended to ``ledger``."""
    failures, _ = collect(runner, Path(base), list(fresh))
    return [attempt(collector, f.case, base=base, runner=runner, proposer=proposer, pool=pool, cfg=cfg,
                    workdir=workdir, ledger=ledger, t=t) for f in failures]


def child_experiment(collectors: Mapping[str, Repairer], shared: Ledger, fresh: Sequence[Case],
                     third: Sequence[Case], *, store: LibraryStore, base: Path, runner: Runner, proposer: Proposer,
                     pool: Sequence[Case], cfg: LoopConfig, workdir: Path, log=print) -> ChildResult:
    """Collect on ``fresh`` with each collector, fit a child from each ledger, compare the children on ``third``.

    ``store`` is the library store the records of ``shared`` refer to (their
    parents are rebuilt from it when the range policy is refit); ``base`` is the
    version every collector and every child starts from.
    """
    workdir = Path(workdir)
    if workdir.exists():
        shutil.rmtree(workdir)
    rounds = [r.round for r in shared.records()]
    t = (max(rounds) + 1) if rounds else 0           # the collection is the round after the shared ledger
    n_shared = shared.trial_count()

    ledgers: Dict[str, Ledger] = {}
    collection: Dict[str, List[Attempt]] = {}
    for name, collector in collectors.items():
        ledgers[name] = shared.fork(workdir / name / "collected.jsonl")
        collection[name] = collect_on(collector, fresh, ledgers[name], t=t, base=base, runner=runner, proposer=proposer,
                                      pool=pool, cfg=cfg, workdir=workdir / name / "restored")
        log(f"[child] collector {name}: {ledgers[name].trial_count() - n_shared} trials on "
            f"{len(collection[name])} failures")
    collected = {name: led.trial_count() - n_shared for name, led in ledgers.items()}
    used = min(collected.values()) if collected else 0

    children: Dict[str, Repairer] = {}
    for name, led in ledgers.items():
        cut = led.prefix(workdir / name / "fitted.jsonl", n_shared + used)
        ctx = Context(store, cut, runner, proposer, list(pool), cfg)
        child = refit(ctx, t, previous=None, seed=cfg.seed)          # from scratch: the collector is discarded
        ctx.cleanup()
        child.meta.update(collector=name, trials_from_collection=used)
        child.save(workdir / name / "child")
        children[f"child({name})"] = child
        log(f"[child] child of {name}: ranker n={child.ranker.n} fitted={child.ranker.fitted}, "
            f"{len(child.plays)} plays, range policy updates={child.policy.updates}")

    comparison = compare(children, third, base=base, runner=runner, proposer=proposer, pool=pool, cfg=cfg,
                         workdir=workdir / "third", log=log) if third else None
    return ChildResult(n_shared, collected, used, children, collection, comparison)
