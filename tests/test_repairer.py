"""The learned parts of the repairer: ranker, plays (with replay), and the Claude proposer's tool loop."""
import json
import random
import shutil

import pytest

from relay.ledger import Evidence, EvidenceItem, Failure, Ledger, Outcome, Record, Trial
from relay.library import LibraryStore
from relay.loop import Context, LoopConfig, investigate
from relay.paths import LIBRARY_ROOT
from relay.range import PPOConfig, RangeConfig
from relay.repairer import Play, PlayBook, PlayError, Repairer, draft_from_ledger, replay
from relay.sim.runner import ProxyRunner
from relay.sim.synthetic import creep_cases
from relay.structure import Candidate, Prediction
from relay.structure.claude import ClaudeConfig, ClaudeProposer, system_prompt, tool_list
from relay.structure.cluster import collect
from relay.structure.probe import Probe
from relay.structure.proposer import GridProposer, ProposerError, Request
from relay.structure.ranker import Ranker, choose

CFG = LoopConfig(budget=3, candidates=4, target_seeds=4, regression_seeds=2, regression_cases=3,
                 range=RangeConfig(K=2, target_seeds=4, regression_seeds=1),
                 ppo=PPOConfig(iterations=1, episodes=2, epochs=2), refit_refinements=2)


# --------------------------------------------------------------------------- ranker
def _record(k, operation, symptom, installed):
    failure = Failure(f"f{k}", f"ep{k}", "synthetic", "creep", symptom, 0)
    trace = EvidenceItem("trace", f"trace{k}", {"summary": {"symptom": symptom, "last_step": "stop"}})
    pred = Prediction("plan_clearance_m", "increase", by=0.2)
    if operation == "param":
        cand = Candidate("creep", "param", "v0000", change={"set": {"stop_gap_m": 1.5}}, prediction=pred)
    else:
        cand = Candidate("creep", "guard", "v0000", step="arrived", change={"source": "def arrived(ro, scene, a, p):\n    return True\n"},
                         prediction=pred)
    outcome = Outcome("installed", True) if installed else Outcome("refuted", False)
    return Record(f"t{k:06d}", 0, failure, Evidence((trace,)), Trial(cand, order=k % 2, pool=2), outcome)


def test_ranker_learns_which_operation_gets_installed():
    # parameter changes repair planned collisions; guard rewrites do not (with two exceptions each way)
    records = []
    for k in range(24):
        op = "param" if k % 2 == 0 else "guard"
        installed = (op == "param") != (k in (4, 7))
        records.append(_record(k, op, "collision/planned", installed))
    few = Ranker.fit(records[:6])
    assert not few.fitted and few.n == 6                                   # too little to fit
    x, param, guard = records[0].evidence, records[0].trial.candidate, records[1].trial.candidate
    assert [s.order for s in few.rank(x, [(guard, 1), (param, 0)])] == [0, 1]              # proposer's order
    assert [s.order for s in few.rank(x, [(guard, 0), (param, 1)], support={1: 1.0})] == [1, 0]   # a play moves one up

    ranker = Ranker.fit(records)
    assert ranker.fitted and ranker.n == 24 and ranker.positives == 12
    assert ranker.score(x, param) > 0.6 > 0.4 > ranker.score(x, guard)
    ranked = ranker.rank(x, [(guard, 0), (param, 1)])
    assert ranked[0].candidate is param and ranked[0].score > ranked[1].score      # against the proposer's order
    again = Ranker.from_json(json.loads(json.dumps(ranker.to_json())))
    assert again.score(x, param) == pytest.approx(ranker.score(x, param))
    assert not Ranker.fit([_record(k, "param", "collision/planned", True) for k in range(12)]).fitted   # one class

    assert choose(ranked, 0.0, random.Random(0)) == (ranked[0], 0, False)
    picks = [choose(ranked * 2, 1.0, random.Random(s)) for s in range(20)]
    assert all(rank > 0 and explored for _c, rank, explored in picks) and len({r for _c, r, _e in picks}) > 1
    with pytest.raises(ValueError):
        choose([], 0.0, random.Random(0))


# --------------------------------------------------------------------------- plays
@pytest.fixture()
def ctx(tmp_path):
    shutil.copytree(LIBRARY_ROOT / "v0000", tmp_path / "library" / "v0000")
    store = LibraryStore(tmp_path / "library")
    return Context(store, Ledger(tmp_path / "ledger.jsonl"), ProxyRunner(workers=0, verifier=False), GridProposer(),
                   creep_cases(), CFG)


def _failure(ctx, episode):
    failures, _ = collect(ctx.runner, ctx.store.path("v0000"), ctx.pool)
    return next(f for f in failures if f.case.episode == episode)


PLAY = dict(id="creep_stops_short", when={"primitive": "creep", "symptom": "collision/planned"},
            query={"tool": "contact", "args": {}}, observe={"field": "perceived_at_start", "op": "==", "value": True},
            cause="the planned stop leaves too little room to a moving object",
            then={"operation": "param", "step": "stop_gap_m", "hint": "raise it"})


def test_a_play_is_kept_only_if_the_ledger_bears_it_out(ctx):
    fc = _failure(ctx, "cyclist")
    inv = investigate(ctx, Repairer.initial(), fc, 0)
    assert inv.installed
    records = ctx.ledger.records()
    good = Play(**PLAY, evidence=(inv.trials[-1],))
    result = replay(good, records, ctx.probe_of)
    assert result["retained"] and result["agree"] == 1 and result["against"] == 0

    wrong_observation = Play(**{**PLAY, "id": "wrong", "observe": {"field": "perceived_at_start", "op": "==",
                                                                    "value": False}}, evidence=(inv.trials[-1],))
    assert not replay(wrong_observation, records, ctx.probe_of)["retained"]
    assert not replay(Play(**PLAY, evidence=("t999999",)), records, ctx.probe_of)["retained"]     # cites nothing real
    assert not replay(Play(**PLAY), records, ctx.probe_of)["retained"]                             # cites nothing
    with pytest.raises(PlayError):
        Play(**{**PLAY, "query": {"tool": "teleport"}})

    # a retained play runs its query on a new failure and points the ranking at the kind of change it names
    book = PlayBook()
    kept = book.retain(good, result)
    assert kept.version == 1 and book.retain(good, result).version == 2
    other = _failure(ctx, "cyclist_far")
    probe = Probe(ctx.runner.trace(ctx.store.path("v0000"), other.case), ctx.store.path("v0000"))
    (finding,) = book.investigate(other.failure, probe)
    assert finding.supported is True
    assert [q.data["tool"] for q in probe.take_queries()] == ["contact"]            # the query became evidence
    pred = Prediction("plan_clearance_m", "increase")
    gap = Candidate("creep", "param", "v0000", change={"set": {"stop_gap_m": 1.5}}, prediction=pred)
    brake = Candidate("creep", "param", "v0000", change={"set": {"decel_mps2": 6.0}}, prediction=pred)
    assert PlayBook.support([finding], gap) == 1.0 and PlayBook.support([finding], brake) == 0.0
    repairer = Repairer(book, Ranker(), Repairer.initial().policy)
    assert repairer.rank(Evidence(), [(brake, 0), (gap, 1)], [finding])[0].candidate is gap
    assert book.investigate(_failure(ctx, "hidden_post").failure, probe) == []      # another symptom: does not fire
    assert "creep_stops_short" in kept.text() and PlayBook.from_json(book.to_json()).plays.keys() == book.plays.keys()


def test_plays_are_drafted_from_repeated_confirmed_trials(ctx):
    for episode in ("cyclist", "cyclist_far"):                          # both from v0000: restore between them
        investigate(ctx, Repairer.initial(), _failure(ctx, episode), 0)
        ctx.store.revert("v0000")
    records = ctx.ledger.records()
    drafts = draft_from_ledger(records, ctx.probe_of, min_support=2)
    assert drafts and all(replay(d, records, ctx.probe_of)["retained"] for d in drafts)
    assert drafts[0].when == {"primitive": "creep", "symptom": "collision/planned"} and len(drafts[0].evidence) >= 2
    assert draft_from_ledger(records[:1], ctx.probe_of, min_support=2) == []


# --------------------------------------------------------------------------- the model's tool loop
class FakeResponse:
    def __init__(self, content, stop_reason="tool_use"):
        self.data = {"content": content, "stop_reason": stop_reason,
                     "usage": {"input_tokens": 10, "output_tokens": 5}}

    def to_dict(self):
        return self.data


class FakeClient:
    """Plays back scripted responses and records the requests it was sent."""

    def __init__(self, script):
        self.script, self.requests = list(script), []
        self.messages = self

    def create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs)))
        return FakeResponse(*self.script.pop(0))


def _use(k, tool, **args):
    return {"type": "tool_use", "id": f"toolu_{k}", "name": tool, "input": args}


def _cand(**change):
    return {"primitive": "creep", "operation": "param", "change": {"set": change},
            "prediction": {"quantity": "plan_clearance_m", "direction": "increase", "by": 0.2},
            "rationale": "the stop gap is smaller than the distance the cyclist closes"}


def _request(ctx, n=4):
    fc = _failure(ctx, "cyclist")
    library = ctx.store.path("v0000")
    return Request(fc.failure, Probe(ctx.runner.trace(library, fc.case), library), library, "v0000", n=n)


def test_claude_proposer_runs_the_tool_loop_and_replays_from_cache(ctx, tmp_path):
    script = [
        ([{"type": "thinking", "thinking": "", "signature": "sig"}, _use(1, "contact"),
          _use(2, "read_primitive", name="creep"), _use(3, "measure", quantity="nonsense")],),
        ([_use(4, "propose", diagnosis="stops too close", candidates=[_cand(no_such_param=1.0), _cand(stop_gap_m=1.5)])],),
        ([_use(5, "propose", diagnosis="stops too close", candidates=[_cand(stop_gap_m=2.0)])],),
    ]
    client = FakeClient(script)
    cfg = ClaudeConfig(cache=tmp_path / "cache")
    request = _request(ctx)
    proposal = ClaudeProposer(cfg, client).propose(request)
    assert [c.change["set"] for c in proposal.candidates] == [{"stop_gap_m": 1.5}, {"stop_gap_m": 2.0}]
    assert proposal.candidates[0].parent == "v0000" and proposal.diagnosis == "stops too close"
    assert len(proposal.dropped) == 1 and "no_such_param" in proposal.dropped[0][0] + proposal.dropped[0][1]
    assert [q.data["tool"] for q in request.probe.take_queries()] == ["contact"]     # tool calls are evidence

    first, second, third = client.requests
    assert first["model"] == "claude-opus-5-5" and first["thinking"] == {"type": "adaptive"}
    assert first["output_config"] == {"effort": "high"} and "temperature" not in first
    assert first["system"][0]["cache_control"] == {"type": "ephemeral"} and first["system"][0]["text"] == system_prompt()
    assert first["tools"] == tool_list() and first["messages"][0]["role"] == "user"
    assert "collision/planned" in first["messages"][0]["content"]
    assert second["messages"][1]["content"][0]["type"] == "thinking"           # thinking goes back unchanged
    results = second["messages"][2]["content"]
    assert [r["tool_use_id"] for r in results] == ["toolu_1", "toolu_2", "toolu_3"]     # one message, all results
    assert "def " in results[1]["content"] and results[2].get("is_error") and not results[0].get("is_error")
    assert third["messages"][-1]["content"][0]["is_error"]                    # the rejected candidate came back

    class Offline:
        class messages:
            @staticmethod
            def create(**_kw):
                raise AssertionError("the cache should have answered")

    replayed = ClaudeProposer(cfg, Offline())
    again = replayed.propose(_request(ctx))
    assert [c.to_json() for c in again.candidates] == [c.to_json() for c in proposal.candidates]
    assert replayed.usage["cached"] == 3 and replayed.usage["requests"] == 0


def test_claude_proposer_failure_modes(ctx, tmp_path):
    cfg = ClaudeConfig(cache=tmp_path / "cache", max_turns=3)
    with pytest.raises(ProposerError, match="declined"):
        ClaudeProposer(cfg, FakeClient([([], "refusal")])).propose(_request(ctx))
    text = [{"type": "text", "text": "I think the gap is too small."}]
    cfg2 = ClaudeConfig(cache=tmp_path / "cache2", max_turns=3)
    client = FakeClient([(text, "end_turn"), (text + [{"type": "text", "text": "."}], "end_turn")])
    with pytest.raises(ProposerError, match="without calling propose"):
        ClaudeProposer(cfg2, client).propose(_request(ctx))
    assert client.requests[1]["messages"][-1]["content"] == "Finish by calling the propose tool."
    cfg3 = ClaudeConfig(cache=tmp_path / "cache3", max_turns=2)
    loop = FakeClient([([_use(k, "contact")],) for k in range(1, 4)])
    with pytest.raises(ProposerError, match="within 2 turns"):
        ClaudeProposer(cfg3, loop).propose(_request(ctx))
    ranged = FakeClient([([_use(1, "set_range", ranges={"speed_mps": [0.5, 1.0]})],)])
    out = ClaudeProposer(ClaudeConfig(cache=tmp_path / "cache4"), ranged).propose_range(
        "creep", "def crawl(ro, scene, a, p): ...\n", {"speed_mps": (0.5, 2.0)}, {"speed_mps": [0.2, 3.0]}, {"S_tgt": 0.4})
    assert out == {"speed_mps": [0.5, 1.0]}
