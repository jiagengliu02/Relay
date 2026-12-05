"""U: refit the repairer from the ledger, I_{t+1} = U(L_t).

* ranker        refit from scratch on every closed trial up to and including round t;
* range policy  PPO on fresh refinement episodes over the failures of each round.  Given the
                previous repairer I_t only round t is added to its policy; without it (a child
                fitted from scratch) the rounds of the ledger are replayed in order from the
                initial policy;
* plays         the proposer drafts new plays or revisions from the ledger; each draft is
                replayed against the records it cites and against counterexamples, and only
                those that pass are kept, under the next version number.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from relay.range.policy import RangePolicy
from relay.range.ppo import train
from relay.repairer.plays import PlayBook, replay
from relay.repairer.repairer import Repairer
from relay.structure.ranker import Ranker


def refit(ctx, upto_round: int, previous: Optional[Repairer] = None, seed: int = 0) -> Repairer:
    """The repairer for round ``upto_round + 1``.  ``ctx`` is a :class:`relay.loop.context.Context`."""
    records = ctx.ledger.records(before_round=upto_round + 1)
    ranker = Ranker.fit(records)

    warm = previous is not None and previous.index == upto_round
    policy = previous.policy.clone() if warm else RangePolicy(seed=seed)
    rounds = [upto_round] if warm else sorted({r.round for r in records})
    ppo_log: List[Dict[str, Any]] = []
    for r in rounds:
        envs = ctx.refinements([rec for rec in records if rec.round == r])
        ppo_log += [{"round": r, **row} for row in train(policy, envs, ctx.cfg.ppo, seed=seed + r)]

    plays = previous.plays.copy() if warm else PlayBook()
    play_log = []
    for draft in ctx.proposer.draft_plays(records, plays, ctx.probe_of):
        result = replay(draft, records, ctx.probe_of)
        play_log.append({"id": draft.id, **result})
        if result["retained"]:
            plays.retain(draft, result)

    meta = {"records": len(records), "ranker": {"n": ranker.n, "positives": ranker.positives,
                                                "fitted": ranker.fitted},
            "ppo": ppo_log, "plays": play_log, "proposer": getattr(ctx.proposer, "name", "?"),
            "from_scratch": not warm, "seed": seed}
    return Repairer(plays, ranker, policy, index=upto_round + 1, meta=meta)
