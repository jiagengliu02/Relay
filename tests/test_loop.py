"""The whole chain on hand-built scenes: failures -> investigation -> ledger -> install -> refit."""
import json
import shutil

import pytest

from relay.ledger import Ledger
from relay.library import LibraryStore
from relay.loop import Context, LoopConfig, investigate, run_round
from relay.paths import LIBRARY_ROOT
from relay.range import PPOConfig, RangeConfig
from relay.repairer import Repairer, RepairerStore
from relay.sim.runner import ProxyRunner, Task
from relay.sim.synthetic import creep_cases
from relay.structure import Candidate, Prediction
from relay.structure.cluster import cluster, collect
from relay.structure.proposer import GridProposer, ScriptedProposer

CFG = LoopConfig(budget=3, candidates=4, target_seeds=4, regression_seeds=2, regression_cases=3,
                 range=RangeConfig(K=3, target_seeds=4, regression_seeds=1),
                 ppo=PPOConfig(iterations=1, episodes=2, epochs=2), refit_refinements=2)


@pytest.fixture()
def ctx(tmp_path):
    shutil.copytree(LIBRARY_ROOT / "v0000", tmp_path / "library" / "v0000")
    store = LibraryStore(tmp_path / "library")
    return Context(store, Ledger(tmp_path / "ledger.jsonl"), ProxyRunner(workers=0, verifier=False), GridProposer(),
                   creep_cases(), CFG)


def test_failures_are_found_and_clustered(ctx):
    failures, passing = collect(ctx.runner, ctx.store.path(), ctx.pool)
    by = {c.key: sorted(m.case.episode for m in c.members) for c in cluster(failures)}
    assert by == {("creep", "collision/planned"): ["cyclist", "cyclist_far"],
                  ("creep", "collision/unseen"): ["hidden_post"]}
    assert sorted(c.episode for c in passing) == ["far_wall", "open_road", "walker"]


def test_a_confirmed_parameter_change_is_installed(ctx):
    failures, _ = collect(ctx.runner, ctx.store.path(), ctx.pool)
    fc = next(f for f in failures if f.case.episode == "cyclist")
    inv = investigate(ctx, Repairer.initial(), fc, 0)
    assert inv.installed == "v0001" and ctx.store.head == "v0001"
    record = ctx.ledger.record(inv.trials[-1])
    assert record.outcome.installed and record.outcome.prediction_held is True
    assert record.outcome.metrics["dS_tgt"] > 0 and record.outcome.rollouts > 0
    assert record.trial.candidate.parent == "v0000"
    assert [i.kind for i in record.evidence.items][0] == "trace"            # x: what was known at the choice
    # the installed library no longer fails there, the original still does
    again = ctx.runner.run(ctx.store.path(), [Task(fc.case)])[0]
    assert not again.failed and ctx.runner.run(ctx.store.path("v0000"), [Task(fc.case)])[0].failed
    assert ctx.store.info("v0001")["trial"] == inv.trials[-1]
    ctx.ledger.verify()


def test_refuted_and_insufficient_candidates_are_recorded_not_installed(ctx):
    # raising the look of the crawl speed cannot help; the prediction (more clearance) fails
    wrong = Candidate("creep", "param", "v0000", change={"set": {"decel_mps2": 1.0}},
                      prediction=Prediction("clearance_m", "increase", by=0.2), rationale="brakes too hard")
    ctx.proposer = ScriptedProposer([wrong])
    failures, _ = collect(ctx.runner, ctx.store.path(), ctx.pool)
    fc = next(f for f in failures if f.case.episode == "cyclist_far")
    inv = investigate(ctx, Repairer.initial(), fc, 0)
    assert inv.installed is None and ctx.store.head == "v0000"
    kinds = {ctx.ledger.record(t).outcome.kind for t in inv.trials}
    assert kinds <= {"refuted", "confirmed_insufficient", "range_collapse"} and kinds
    assert not list(ctx.store.scratch_root.glob("*"))                        # nothing left behind


def test_a_round_fills_the_ledger_and_refits_the_repairer(ctx, tmp_path):
    report, nxt = run_round(ctx, Repairer.initial(), 0, log=lambda *_: None)
    assert report.failures == 3 and report.library_after != "v0000"
    records = ctx.ledger.records()
    assert len(records) >= 2 and all(r.round == 0 for r in records)
    assert nxt.index == 1 and nxt.ranker.n == len(records)
    assert nxt.meta["ppo"] and nxt.policy.updates >= 1                        # the range policy was updated
    # a refit is a function of the ledger: saving and loading gives the same repairer
    saved = RepairerStore(tmp_path / "repairer")
    saved.save(nxt)
    back = saved.load()
    assert back.index == 1 and back.ranker.n == nxt.ranker.n and len(back.plays) == len(nxt.plays)
    json.dumps(report.to_json(), default=str)
    ctx.ledger.verify()
    # the second round starts from the repaired library and has fewer failures
    report2, _ = run_round(ctx, nxt, 1, do_refit=False, log=lambda *_: None)
    assert report2.failures < report.failures


def test_repaired_scenes_are_pinned_as_regression_cases(ctx):
    from dataclasses import replace

    from relay.ledger import Evidence, Failure, Outcome, Trial

    walker = next(c for c in ctx.pool if c.episode == "walker")
    target = next(c for c in ctx.pool if c.episode == "cyclist")
    small = Context(ctx.store, ctx.ledger, ctx.runner, ctx.proposer, ctx.pool, replace(CFG, regression_cases=1))
    before = small.regression_for(target, ctx.store.path())
    assert len(before) == 1 and before[0].episode != "walker"
    cand = Candidate("creep", "range", "v0000")
    tid = ctx.ledger.choose(Failure(walker.id, walker.episode, walker.source, "creep", "collision/planned",
                                    walker.frame), Evidence(), Trial(cand), round=0)
    ctx.ledger.close(tid, Outcome("installed", version="v0001"))
    assert [c.episode for c in small.regression_for(target, ctx.store.path())] == ["walker"]
