"""Restored-vehicle comparison, baselines and the child experiment on hand-built scenes."""
import shutil

import pytest

from relay.eval import (RetrievalRepairer, child_experiment, compare, paired_gain, sign_test, with_hand_range,
                        with_model_range)
from relay.ledger import Ledger
from relay.library import LibraryStore
from relay.loop import Context, LoopConfig, investigate
from relay.paths import LIBRARY_ROOT
from relay.range import PPOConfig, RangeConfig, RangeEnv
from relay.repairer import Repairer
from relay.sim.runner import ProxyRunner
from relay.sim.synthetic import creep_cases
from relay.structure.cluster import collect
from relay.structure.proposer import GridProposer

CFG = LoopConfig(budget=2, candidates=4, target_seeds=4, regression_seeds=2, regression_cases=3, audit_seeds=4,
                 range=RangeConfig(K=2, target_seeds=4, regression_seeds=1),
                 ppo=PPOConfig(iterations=1, episodes=2, epochs=2), refit_refinements=2)


@pytest.fixture()
def ctx(tmp_path):
    shutil.copytree(LIBRARY_ROOT / "v0000", tmp_path / "library" / "v0000")
    store = LibraryStore(tmp_path / "library")
    return Context(store, Ledger(tmp_path / "ledger.jsonl"), ProxyRunner(workers=0, verifier=False), GridProposer(),
                   creep_cases(), CFG)


def _case(ctx, episode):
    return next(c for c in ctx.pool if c.episode == episode)


def test_statistics():
    assert sign_test(5, 0) == pytest.approx(2 / 32)
    assert sign_test(3, 3) == 1.0 and sign_test(0, 0) == 1.0
    g = paired_gain([1, 1, 0, 1], [0, 0, 0, 1], draws=2000)
    assert g["delta"] == pytest.approx(0.5) and (g["wins"], g["losses"], g["ties"]) == (2, 0, 2)
    assert g["ci95"][0] <= 0.5 <= g["ci95"][1] and g["p_sign"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        paired_gain([1], [1, 0])


def test_every_repairer_starts_from_the_original_library(ctx, tmp_path):
    base = ctx.store.path("v0000")
    repairers = {"I0": Repairer.initial(), "hand": with_hand_range(Repairer.initial())}
    held_out = [_case(ctx, n) for n in ("cyclist", "cyclist_far", "open_road")]
    cmp = compare(repairers, held_out, base=base, runner=ctx.runner, proposer=ctx.proposer, pool=ctx.pool, cfg=CFG,
                  workdir=tmp_path / "restored", log=lambda *_: None)
    assert cmp.skipped == [_case(ctx, "open_road").id]              # v0000 does not fail there
    assert len(cmp.failures) == 2 and all(len(v) == 2 for v in cmp.attempts.values())
    # nothing carried over: the second failure was investigated too, and the store under test is untouched
    assert all(a.trials >= 1 for a in cmp.attempts["I0"])
    assert ctx.store.versions() == ["v0000"] and len(ctx.ledger) == 0
    first = cmp.attempts["I0"][0]
    assert first.repaired and first.installed_at == 1 and first.audit["dS_tgt"] > 0
    assert "stop_gap_m" in first.change and first.within(1) and not cmp.attempts["I0"][0].within(0)
    rows = {r["repairer"]: r for r in cmp.table(ref="I0")}
    assert rows["I0"]["rate"] == cmp.rate("I0") > 0 and "delta" in rows["hand"] and rows["hand"]["rollouts"] > 0
    assert not list((tmp_path / "restored").rglob("v0000"))         # the restored copies are removed


def test_retrieval_reads_the_raw_ledger(ctx):
    failures, _ = collect(ctx.runner, ctx.store.path(), ctx.pool)
    fc = next(f for f in failures if f.case.episode == "cyclist")
    investigate(ctx, Repairer.initial(), fc, 0)
    baseline = RetrievalRepairer.from_ledger(ctx.ledger.records())
    assert baseline.name.startswith("retrieval") and not baseline.ranker.fitted and len(baseline.plays) == 0
    text = baseline.brief(fc.failure, ctx.ledger)
    assert "installed" in text and "creep" in text
    record = ctx.ledger.records()[-1]
    other = record.trial.candidate
    ranked = baseline.rank(record.evidence, [(other, 0)], [])
    assert ranked[0].score == pytest.approx(1.0)                    # its only neighbour was installed
    assert RetrievalRepairer.from_ledger([]).rank(record.evidence, [(other, 3)], [])[0].score is None


def test_range_baselines(ctx):
    lib = ctx.store.load()
    prim = lib["creep"]
    make = lambda: RangeEnv(ctx.runner, ctx.store.path(), prim, lib.range_of("creep"), [_case(ctx, "open_road")], [],
                            CFG.range)
    env = make()
    hand = with_hand_range(Repairer.initial()).refine(env)
    assert len(hand.visited) == 1 and hand.steps == 0 and hand.box == env.box0

    class Narrower:
        calls = 0

        def propose_range(self, primitive, source, box, envelope, stats):
            Narrower.calls += 1
            assert "def " in source and set(box) == set(envelope) and "S_tgt" in stats
            return {k: [v[0], v[0] + 0.5 * (v[1] - v[0])] for k, v in box.items()}

    env = make()
    out = with_model_range(Repairer.initial(), Narrower(), calls=1).refine(env)
    assert Narrower.calls == 1 and len(out.visited) == 2
    name = next(iter(env.box0))
    assert out.visited[1].box[name][1] < env.box0[name][1]
    with pytest.raises(TypeError):
        with_model_range(Repairer.initial(), GridProposer())


def test_ledger_prefix_keeps_ids_and_the_chain(ctx, tmp_path):
    failures, _ = collect(ctx.runner, ctx.store.path(), ctx.pool)
    for name in ("hidden_post", "cyclist"):
        investigate(ctx, Repairer.initial(), next(f for f in failures if f.case.episode == name), 0)
    n = ctx.ledger.trial_count()
    assert n >= 3
    cut = ctx.ledger.prefix(tmp_path / "cut.jsonl", n - 1)
    cut.verify()
    assert cut.trial_count() == n - 1
    assert [r.trial_id for r in cut.records()] == [r.trial_id for r in ctx.ledger.records()][: n - 1]


def test_child_experiment(ctx, tmp_path):
    base = ctx.store.path("v0000")
    fresh = [_case(ctx, "cyclist"), _case(ctx, "hidden_post")]
    third = [_case(ctx, "cyclist_far")]
    collectors = {"I0": Repairer.initial(), "hand": with_hand_range(Repairer.initial())}
    out = child_experiment(collectors, ctx.ledger, fresh, third, store=ctx.store, base=base, runner=ctx.runner,
                           proposer=ctx.proposer, pool=ctx.pool, cfg=CFG, workdir=tmp_path / "child",
                           log=lambda *_: None)
    assert out.shared_trials == 0 and set(out.collected) == {"I0", "hand"}
    assert out.used == min(out.collected.values()) > 0
    assert set(out.children) == {"child(I0)", "child(hand)"}
    for name in collectors:
        fitted = Ledger(tmp_path / "child" / name / "fitted.jsonl")
        fitted.verify()
        assert fitted.trial_count() == out.used                    # both children see the same number of trials
        assert Repairer.load(tmp_path / "child" / name / "child").index == 1
    assert all(c.meta["from_scratch"] for c in out.children.values())
    assert out.comparison.failures == [third[0].id] and set(out.comparison.attempts) == set(out.children)
    assert ctx.store.versions() == ["v0000"] and len(ctx.ledger) == 0
