#!/usr/bin/env python
"""Run evolution rounds on the proxy.

    python tools/evolve.py --rounds 2                       # E_0 cases, no model (the fixed menu of changes)
    python tools/evolve.py --rounds 2 --proposer claude     # M = Claude (needs the anthropic SDK and credentials)
    python tools/evolve.py --name trial --fresh --max-failures 6 --workers 32

A run lives in ``artifacts/runs/<name>/``: its own library root (starting from
a copy of E_0, so ``library/`` in the repository is never changed), the
ledger, the repairers I0000, I0001, ... and one report per round.  Running the
same name again continues after the last finished round.

The cases are split by route into improvement / held-out / third; only the
improvement part is used here (the other two are for ``tools/evaluate.py``).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relay.ledger import Ledger                                    # noqa: E402
from relay.library import LibraryStore                             # noqa: E402
from relay.loop import Context, LoopConfig, run_round, save_report  # noqa: E402
from relay.paths import ARTIFACTS, LIBRARY_ROOT                    # noqa: E402
from relay.repairer import RepairerStore                           # noqa: E402
from relay.sim.cases import e0_cases, split                        # noqa: E402
from relay.sim.runner import ProxyRunner                           # noqa: E402

E0_VERSION = "v0000"


def make_proposer(kind: str, model: str = "", effort: str = ""):
    if kind == "grid":
        from relay.structure.proposer import GridProposer

        return GridProposer()
    from relay.structure.claude import ClaudeConfig, ClaudeProposer

    cfg = ClaudeConfig(**{k: v for k, v in (("model", model), ("effort", effort)) if v})
    if kind == "claude-cli":                     # the local Claude Code login, no API key
        from relay.structure.claude_cli import ClaudeCLIProposer

        return ClaudeCLIProposer(cfg)
    return ClaudeProposer(cfg)


def cases_for(source: str, seed: int):
    """(improvement, held-out, third) cases.

    ``carla:<run>``: every maneuver of every route of that CARLA run is an improvement case (the
    failures to repair and the regression scenes); no held-out split.
    """
    if source.startswith("carla:"):
        from relay.sim.cases import run_cases

        return run_cases(source), [], []
    if source.startswith("handover:"):           # handover:<name>[@<episode regex>], see relay.sim.cases.handover_cases
        from relay.sim.cases import handover_cases

        name, _, regex = source[len("handover:"):].partition("@")
        return handover_cases(name, regex), [], []
    if source.startswith("handover-stuck:"):     # the same, plus lane_bypass asked where those runs sat stuck
        from relay.sim.cases import handover_cases, stuck_bypass_cases

        name, _, regex = source[len("handover-stuck:"):].partition("@")
        return handover_cases(name, regex) + stuck_bypass_cases(name, regex), [], []
    if source.startswith("handover-located:"):   # the same, with lane_bypass at the located stuck decisions
        from relay.sim.cases import handover_cases, located_bypass_cases

        name, _, regex = source[len("handover-located:"):].partition("@")
        return handover_cases(name, regex) + located_bypass_cases(name, regex), [], []
    if source == "synthetic":
        from relay.sim.synthetic import creep_cases

        cases = creep_cases()
        return cases, cases, cases
    return split(e0_cases(), (0.5, 0.25, 0.25), seed)


def open_run(name: str, fresh: bool = False):
    run = ARTIFACTS / "runs" / name
    if fresh and run.exists():
        shutil.rmtree(run)
    if not (run / "library" / E0_VERSION).exists():
        shutil.copytree(LIBRARY_ROOT / E0_VERSION, run / "library" / E0_VERSION,
                        ignore=shutil.ignore_patterns("__pycache__"))
    return run, LibraryStore(run / "library"), Ledger(run / "ledger.jsonl"), RepairerStore(run / "repairer")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="proxy")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--proposer", choices=("grid", "claude", "claude-cli"), default="grid")
    ap.add_argument("--model", default="")
    ap.add_argument("--effort", default="")
    ap.add_argument("--cases", default="e0", help="e0 | synthetic | carla:<run dir under artifacts/carla> | handover:<handover_eval name>[@<episode regex>]")
    ap.add_argument("--targets", choices=("all", "implicated"), default="all",
                    help="implicated: only proxy failures of maneuvers a real CARLA failure implicates")
    ap.add_argument("--target-regex", default="",
                    help="investigate only failures whose episode matches, e.g. '^Base_CustomObstacles_'")
    ap.add_argument("--budget", type=int, default=LoopConfig.budget)
    ap.add_argument("--max-failures", type=int, default=None, help="investigations per round (default: all)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fresh", action="store_true", help="delete the run and start from E_0")
    args = ap.parse_args()

    run, store, ledger, repairers = open_run(args.name, args.fresh)
    improvement, held_out, third = cases_for(args.cases, args.seed)
    cfg = LoopConfig(budget=args.budget, seed=args.seed, targets=args.targets, target_regex=args.target_regex)
    (run / "run.json").write_text(json.dumps(
        {"cases": args.cases, "seed": args.seed, "proposer": args.proposer, "model": args.model,
         "effort": args.effort, "targets": args.targets, "target_regex": args.target_regex, "budget": args.budget,
         "improvement": len(improvement), "held_out": len(held_out), "third": len(third)}, indent=1) + "\n")
    done = repairers.indices()
    first = done[-1] if done else 0
    repairer = repairers.load()
    if not done:
        repairers.save(repairer)                                  # I_0
    print(f"run {run}: {len(improvement)} improvement cases, library {store.head}, repairer {repairer.name}")
    with ProxyRunner(workers=args.workers) as runner:
        ctx = Context(store, ledger, runner, make_proposer(args.proposer, args.model, args.effort), improvement, cfg)
        for t in range(first, first + args.rounds):
            t0 = time.time()
            report, repairer = run_round(ctx, repairer, t, max_failures=args.max_failures)
            repairers.save(repairer)
            save_report(report, run / "rounds" / f"round_{t:04d}.json")
            kinds = [k for inv in report.investigations for k in inv.outcomes]
            print(f"[round {t}] {report.library_before} -> {report.library_after}; {len(kinds)} trials "
                  f"({', '.join(f'{k}={kinds.count(k)}' for k in sorted(set(kinds)))}); "
                  f"{report.rollouts} rollouts, {time.time() - t0:.0f} s")
        usage = getattr(ctx.proposer, "usage", None)
        if usage:
            print("model usage:", usage)
    ledger.verify()


if __name__ == "__main__":
    main()
