"""Restored-vehicle comparison: did the repairer get better, or only the library larger?

For every held-out failure g, each repairer is given

* a fresh copy of the starting library v0000 (its own library root, so nothing
  an earlier failure or another repairer installed carries over),
* the same proposer M, tools Q and trial budget B,
* the same random draws (the investigation is seeded by the failure, not by
  the repairer),

and its investigation is run as in a round.  A repair it installs is then
audited against v0000 on seeds no investigation ever uses (``AUDIT_SEED0``...):

    Y_g(I; B) = 1  iff  a repair was installed within B trials
                        and, on the audit seeds, dS_tgt > 0 and dS_reg >= -delta_S.

``compare`` runs several repairers over the same failures; ``paired_gain``
gives the paired gain of one over another,

    Delta_B = |G|^-1 * sum_g [Y_g(I) - Y_g(I_ref)],

with a paired bootstrap interval over failures and an exact sign test on the
failures where the two differ.  Trials and rollouts are reported next to the
repair rates: equal rates at equal cost are no evidence of a gain.

The trials of a restored investigation go to a ledger of their own (or to one
the caller passes, as the child experiment does); they never enter the ledger
the repairers were refit from.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from relay.ledger.ledger import Ledger
from relay.library.store import LibraryStore
from relay.loop.context import AUDIT_SEED0, Context, LoopConfig
from relay.loop.investigate import investigate
from relay.rehearsal.paired import rehearse
from relay.repairer.repairer import Repairer
from relay.sim.cases import Case
from relay.sim.runner import Runner
from relay.structure.cluster import collect
from relay.structure.proposer import Proposer


@dataclass
class Attempt:
    failure: str
    repairer: str
    failing: bool = True                 # v0000 fails on it (otherwise there is nothing to repair)
    trials: int = 0
    outcomes: List[str] = field(default_factory=list)
    installed: bool = False
    installed_at: Optional[int] = None   # trials used when the repair was installed (1-based)
    audit: Dict[str, float] = field(default_factory=dict)
    repaired: bool = False               # Y_g(I; B)
    rollouts: int = 0
    proposals: int = 0
    change: str = ""                     # diff of the installed repair against v0000

    def within(self, budget: int) -> bool:
        """Y_g(I; b) for a budget b <= B (the first b trials of the same investigation)."""
        return bool(self.repaired and self.installed_at is not None and self.installed_at <= budget)

    def to_json(self) -> Dict[str, Any]:
        return dict(vars(self))


def restored_store(base: Path, root: Path) -> LibraryStore:
    """A library root that holds v0000 and nothing else (the version keeps its name)."""
    base, root = Path(base), Path(root)
    if root.exists():
        shutil.rmtree(root)
    shutil.copytree(base, root / base.name, ignore=shutil.ignore_patterns("__pycache__"))
    return LibraryStore(root)


def attempt(repairer: Repairer, case: Case, *, base: Path, runner: Runner, proposer: Proposer, pool: Sequence[Case],
            cfg: LoopConfig, workdir: Path, ledger: Optional[Ledger] = None, t: int = 0,
            audit_pool: Optional[Sequence[Case]] = None) -> Attempt:
    """One repairer on one failure, starting from v0000.

    ``pool`` supplies the regression cases of the investigation; ``audit_pool``
    those of the audit (default: the same cases, on the audit seeds).
    """
    tag = hashlib.sha256(f"{repairer.name}|{case.id}".encode()).hexdigest()[:12]
    work = Path(workdir) / tag
    store = restored_store(base, work / "library")
    base_dir = store.path()
    own_ledger = ledger is None
    if own_ledger:                                        # (an empty ledger is falsy: test for None)
        ledger = Ledger(work / "ledger.jsonl")
    ctx = Context(store, ledger, runner, proposer, [c for c in pool if c.id != case.id], cfg, reroute={})
    ctx.reroute.clear()                                   # routes learned elsewhere do not apply to v0000
    out = Attempt(case.id, repairer.name)
    rollouts0 = runner.rollouts
    try:
        failures, _ = collect(runner, base_dir, [case])
        if not failures:
            out.failing = False
            return out
        inv = investigate(ctx, repairer, failures[0], t)
        out.trials, out.outcomes, out.proposals = len(inv.trials), list(inv.outcomes), inv.proposals
        if inv.installed:
            out.installed, out.installed_at = True, len(inv.trials)
            out.change = store.diff(base_dir.name, inv.installed)
            actx = ctx if audit_pool is None else Context(
                store, ledger, runner, proposer, [c for c in audit_pool if c.id != case.id], cfg, reroute={})
            regression = actx.regression_for(case, base_dir)
            paired = rehearse(runner, base_dir, store.path(inv.installed), [case], regression,
                              seeds=range(AUDIT_SEED0, AUDIT_SEED0 + cfg.audit_seeds),
                              regression_seeds=range(AUDIT_SEED0, AUDIT_SEED0 + cfg.regression_seeds),
                              candidate_target=[ctx.routed(case)])
            d = paired.deltas()
            out.audit = {k: round(float(v), 4) for k, v in d.items()}
            out.repaired = bool(d["dS_tgt"] > 0.0 and d["dS_reg"] >= -cfg.thresholds.delta_S)
        return out
    finally:
        out.rollouts = runner.rollouts - rollouts0
        ctx.cleanup()
        shutil.rmtree(work / "library", ignore_errors=True)
        if own_ledger and not out.trials:
            shutil.rmtree(work, ignore_errors=True)


# --------------------------------------------------------------------------- statistics
def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided sign test on the discordant pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def paired_gain(y: Sequence[float], y_ref: Sequence[float], *, draws: int = 10_000, seed: int = 0) -> Dict[str, Any]:
    """Delta = mean(y - y_ref) over failures, with a 95% paired bootstrap interval and the sign test."""
    a, b = np.asarray(y, dtype=float), np.asarray(y_ref, dtype=float)
    if a.shape != b.shape:
        raise ValueError("the two repairers must be scored on the same failures")
    n = len(a)
    if n == 0:
        return {"n": 0, "delta": 0.0, "ci95": [0.0, 0.0], "wins": 0, "losses": 0, "ties": 0, "p_sign": 1.0}
    d = a - b
    idx = np.random.default_rng(seed).integers(0, n, size=(draws, n))
    boot = d[idx].mean(axis=1)
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    return {"n": n, "delta": float(d.mean()), "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "wins": wins, "losses": losses, "ties": n - wins - losses, "p_sign": sign_test(wins, losses)}


# --------------------------------------------------------------------------- the comparison
@dataclass
class Comparison:
    budget: int
    failures: List[str]                              # the failures every repairer was scored on
    attempts: Dict[str, List[Attempt]]               # repairer name -> one attempt per failure, same order
    skipped: List[str] = field(default_factory=list)  # held-out cases v0000 does not fail on

    def y(self, name: str, budget: Optional[int] = None) -> List[float]:
        b = self.budget if budget is None else budget
        return [float(a.within(b)) for a in self.attempts[name]]

    def rate(self, name: str, budget: Optional[int] = None) -> float:
        y = self.y(name, budget)
        return float(np.mean(y)) if y else 0.0

    def cost(self, name: str) -> Dict[str, float]:
        rows = self.attempts[name]
        n = max(len(rows), 1)
        return {"trials": sum(a.trials for a in rows) / n, "rollouts": sum(a.rollouts for a in rows) / n,
                "proposals": sum(a.proposals for a in rows) / n}

    def gain(self, name: str, ref: str, budget: Optional[int] = None, **kw) -> Dict[str, Any]:
        return paired_gain(self.y(name, budget), self.y(ref, budget), **kw)

    def table(self, ref: Optional[str] = None) -> List[Dict[str, Any]]:
        """One row per repairer: repair rate at B and at B = 1, cost, and the gain over ``ref``."""
        rows = []
        for name in self.attempts:
            row = {"repairer": name, "n": len(self.failures), "rate": round(self.rate(name), 4),
                   "rate_B1": round(self.rate(name, 1), 4), **{k: round(v, 2) for k, v in self.cost(name).items()}}
            if ref and ref in self.attempts and name != ref:
                g = self.gain(name, ref)
                row.update(delta=round(g["delta"], 4), ci95=[round(v, 4) for v in g["ci95"]],
                           p_sign=round(g["p_sign"], 4), wins=g["wins"], losses=g["losses"])
            rows.append(row)
        return rows

    def to_json(self) -> Dict[str, Any]:
        return {"budget": self.budget, "failures": self.failures, "skipped": self.skipped,
                "attempts": {k: [a.to_json() for a in v] for k, v in self.attempts.items()}}

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=1, default=str) + "\n")


def compare(repairers: Mapping[str, Repairer], held_out: Sequence[Case], *, base: Path, runner: Runner,
            proposer: Proposer, pool: Sequence[Case], cfg: LoopConfig, workdir: Path,
            audit_pool: Optional[Sequence[Case]] = None, max_failures: Optional[int] = None,
            log=print) -> Comparison:
    """Every repairer on every held-out failure of v0000, each time from a restored v0000."""
    failures, _passing = collect(runner, Path(base), list(held_out))
    failing = [f.case for f in failures][:max_failures]
    out = Comparison(cfg.budget, [c.id for c in failing], {name: [] for name in repairers},
                     [c.id for c in held_out if c.id not in {f.case.id for f in failures}])
    for case in failing:
        for name, repairer in repairers.items():
            a = attempt(repairer, case, base=base, runner=runner, proposer=proposer, pool=pool, cfg=cfg,
                        workdir=Path(workdir) / name, audit_pool=audit_pool)
            a.repairer = name
            out.attempts[name].append(a)
            log(f"[restored] {name:<24s} {case.id}: {', '.join(a.outcomes) or 'no trial'}"
                + (" -> repaired" if a.repaired else " -> installed, failed the audit" if a.installed else ""))
    return out
