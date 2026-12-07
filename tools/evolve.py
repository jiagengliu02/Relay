#!/usr/bin/env python
"""Run evolution rounds on the proxy.

    python tools/evolve.py --rounds 1                       # cases of the evaluation, fixed menu of changes
    python tools/evolve.py --rounds 1 --proposer claude     # M = Claude
    python tools/evolve.py --name trial --fresh --max-failures 6 --workers 32

The cases are every maneuver committed in the CARLA evaluation being improved
(``relay.paths.EVAL_RUN``, id ``EVAL_ID``); with a diagnosis of that evaluation
(``tools/diagnose.py``; default: its newest one) each case also carries the
cluster of the failure event it belongs to.

A run lives in ``artifacts/runs/<name>/``: its own library root (starting from
a copy of v0000, so ``library/`` in the repository is never changed), the
ledger, the repairers I0000, I0001, ... and one report per round.  Running the
same name again continues after the last finished round.

``--split episode`` divides the cases by route into improvement / held-out /
third (the other two are for ``tools/evaluate.py``); ``--split none`` (default,
for a small batch) uses every case for improvement.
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
from relay.paths import ARTIFACTS, EVAL_ID, EVAL_RUN, LIBRARY_ROOT, latest_diagnosis  # noqa: E402
from relay.repairer import RepairerStore                           # noqa: E402
from relay.sim.cases import eval_cases, split                      # noqa: E402
from relay.sim.runner import ProxyRunner                           # noqa: E402

BASE_VERSION = "v0000"


def make_proposer(kind: str, model: str = "", effort: str = "medium", backend: str = "cli", log_dir=None):
    """``grid``: the fixed menu of changes; ``claude``: the coding model M, through the signed-in ``claude`` CLI
    (``backend="cli"``, default) or the anthropic SDK with an API key (``backend="api"``)."""
    if kind == "grid":
        from relay.structure.proposer import GridProposer

        return GridProposer()
    from relay.structure.claude import ClaudeConfig, ClaudeProposer

    kw = {"effort": effort, **({"model": model} if model else {})}
    if backend == "api":
        return ClaudeProposer(ClaudeConfig(**kw))
    from relay.structure.claude_cli import CliClient

    kw["cache"] = ARTIFACTS / "cache" / "proposer_cli"
    return ClaudeProposer(ClaudeConfig(**kw), client=CliClient(effort=effort, log_dir=log_dir))


def cases_for(source: str, seed: int, diagnosis=None, split_mode: str = "none"):
    """(improvement, held-out, third) cases."""
    if source == "synthetic":
        from relay.sim.synthetic import creep_cases

        cases = creep_cases()
        return cases, cases, cases
    cases = eval_cases(EVAL_RUN, EVAL_ID, diagnosis if diagnosis is not None else latest_diagnosis())
    if split_mode == "none":
        return cases, cases, cases
    return split(cases, (0.5, 0.25, 0.25), seed)


def open_run(name: str, fresh: bool = False):
    run = ARTIFACTS / "runs" / name
    if fresh and run.exists():
        shutil.rmtree(run)
    if not (run / "library" / BASE_VERSION).exists():
        shutil.copytree(LIBRARY_ROOT / BASE_VERSION, run / "library" / BASE_VERSION,
                        ignore=shutil.ignore_patterns("__pycache__"))
    return run, LibraryStore(run / "library"), Ledger(run / "ledger.jsonl"), RepairerStore(run / "repairer")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="proxy")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--proposer", choices=("grid", "claude"), default="grid")
    ap.add_argument("--model", default="", help="proposer model (default: ClaudeConfig.model, Opus 5.5)")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--backend", choices=("cli", "api"), default="cli", help="how the claude proposer is called")
    ap.add_argument("--cases", choices=("eval", "synthetic"), default="eval")
    ap.add_argument("--diagnosis", type=Path, default=None, help="relay.diagnose output (default: the newest)")
    ap.add_argument("--split", choices=("none", "episode"), default="none")
    ap.add_argument("--budget", type=int, default=LoopConfig.budget)
    ap.add_argument("--max-failures", type=int, default=None, help="investigations per round (default: all)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fresh", action="store_true", help="delete the run and start from v0000")
    args = ap.parse_args()

    run, store, ledger, repairers = open_run(args.name, args.fresh)
    diagnosis = args.diagnosis or (latest_diagnosis() if args.cases == "eval" else None)
    improvement, held_out, third = cases_for(args.cases, args.seed, diagnosis, args.split)
    cfg = LoopConfig(budget=args.budget, seed=args.seed)
    (run / "run.json").write_text(json.dumps(
        {"cases": args.cases, "eval_id": EVAL_ID, "eval_run": str(EVAL_RUN),
         "diagnosis": str(diagnosis) if diagnosis else None, "split": args.split, "seed": args.seed, "proposer": args.proposer, "model": args.model, "effort": args.effort, "backend": args.backend,
         "improvement": len(improvement), "held_out": len(held_out), "third": len(third)}, indent=1) + "\n")
    done = repairers.indices()
    first = done[-1] if done else 0
    repairer = repairers.load()
    if not done:
        repairers.save(repairer)                                  # I_0
    print(f"run {run}: {len(improvement)} improvement cases, library {store.head}, repairer {repairer.name}")
    with ProxyRunner(workers=args.workers) as runner:
        ctx = Context(store, ledger, runner, make_proposer(args.proposer, args.model, args.effort, args.backend, run), improvement, cfg)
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
