#!/usr/bin/env python
"""Test whether the repairer of a run improved (proxy).

    python tools/evaluate.py restored --name proxy            # I_0 vs the latest I_t vs retrieval, on held-out failures
    python tools/evaluate.py restored --name proxy --ranges   # also hand-written and model-written ranges
    python tools/evaluate.py child --name proxy               # children of I_0 and I_t, compared on the third set

Reads the run made by ``tools/evolve.py`` (same ``--cases`` and ``--seed``, so
the split is the same) and writes ``artifacts/runs/<name>/eval/``.  Every
repairer starts each failure from a restored v0000.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evolve import BASE_VERSION, cases_for, make_proposer, open_run   # noqa: E402

from relay.eval import RetrievalRepairer, child_experiment, compare, with_hand_range, with_model_range  # noqa: E402
from relay.loop import LoopConfig                                   # noqa: E402
from relay.repairer import Repairer                                 # noqa: E402
from relay.sim.runner import ProxyRunner                            # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=("restored", "child"))
    ap.add_argument("--name", default="proxy")
    ap.add_argument("--proposer", choices=("grid", "claude"), default="grid")
    ap.add_argument("--model", default="")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--backend", choices=("cli", "api"), default="cli")
    ap.add_argument("--cases", choices=("eval", "synthetic"), default="eval")
    ap.add_argument("--split", choices=("none", "episode"), default="episode")
    ap.add_argument("--budget", type=int, default=LoopConfig.budget)
    ap.add_argument("--checkpoint", type=int, default=None, help="repairer index to test (default: the latest)")
    ap.add_argument("--ranges", action="store_true", help="add the hand-written and model-written range baselines")
    ap.add_argument("--max-failures", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run, store, ledger, repairers = open_run(args.name)
    improvement, held_out, third = cases_for(args.cases, args.seed, split_mode=args.split)
    cfg = LoopConfig(budget=args.budget, seed=args.seed)
    proposer = make_proposer(args.proposer, args.model, args.effort, args.backend)
    base = store.path(BASE_VERSION)
    learned = repairers.load(args.checkpoint)
    initial = Repairer.initial(args.seed)
    out = run / "eval"
    with ProxyRunner(workers=args.workers) as runner:
        if args.experiment == "restored":
            arms = {"I0": initial, learned.name: learned,
                    "retrieval": RetrievalRepairer.from_ledger(ledger.records(before_round=learned.index), args.seed)}
            if args.ranges:
                arms[f"{learned.name}+hand-range"] = with_hand_range(learned)
                if hasattr(proposer, "propose_range"):
                    arms[f"{learned.name}+model-range"] = with_model_range(learned, proposer)
            cmp = compare(arms, held_out, base=base, runner=runner, proposer=proposer, pool=improvement, cfg=cfg,
                          workdir=out / "restored_work", max_failures=args.max_failures)
            cmp.save(out / f"restored_{learned.name}.json")
            for row in cmp.table(ref="I0"):
                print(json.dumps(row))
        else:
            result = child_experiment({"I0": initial, learned.name: learned}, ledger, held_out, third, store=store,
                                      base=base, runner=runner, proposer=proposer, pool=improvement, cfg=cfg,
                                      workdir=out / "child_work")
            (out / f"child_{learned.name}.json").write_text(json.dumps(result.to_json(), indent=1, default=str) + "\n")
            print(json.dumps({"shared_trials": result.shared_trials, "collected": result.collected,
                              "used": result.used}))
            if result.comparison:
                names = list(result.comparison.attempts)
                for row in result.comparison.table(ref=names[0]):
                    print(json.dumps(row))


if __name__ == "__main__":
    main()
