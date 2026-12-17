import json
import shutil

import pytest

from relay.ledger import Evidence, EvidenceItem, Failure, Ledger, LedgerError, Outcome, Trial
from relay.library import LibraryStore, write_ranges
from relay.paths import LIBRARY_ROOT
from relay.structure import Candidate, Prediction


# ----------------------------------------------------------------------------- library store
@pytest.fixture()
def store(tmp_path):
    shutil.copytree(LIBRARY_ROOT / "v0000", tmp_path / "library" / "v0000")
    return LibraryStore(tmp_path / "library")


def test_scratch_copy_leaves_the_version_untouched(store):
    before = store.load("v0000").digest
    scratch = store.scratch()
    write_ranges(scratch, {"creep": {"speed_mps": [0.8, 1.5]}})
    assert store.load("v0000").digest == before
    assert "creep" in store.diff("v0000", scratch) and "ranges.json" in store.diff("v0000", scratch)


def test_install_then_revert(store):
    scratch = store.scratch()
    write_ranges(scratch, {"creep": {"speed_mps": [0.8, 1.5]}})
    version = store.install(scratch, trial="t000000", note="narrower creep speed")
    assert version == "v0001" and store.head == "v0001" and store.lineage() == ["v0001", "v0000"]
    assert store.info("v0001")["trial"] == "t000000"
    assert store.load().range_of("creep") == {"speed_mps": [0.8, 1.5]}
    store.revert("v0000")
    assert store.head == "v0000" and store.versions() == ["v0000", "v0001"]


def test_install_refuses_a_stale_or_unchanged_or_broken_copy(store):
    unchanged = store.scratch()
    with pytest.raises(RuntimeError, match="identical"):
        store.install(unchanged)

    first, second = store.scratch(), store.scratch()
    write_ranges(first, {"creep": {"speed_mps": [0.8, 1.5]}})
    write_ranges(second, {"creep": {"speed_mps": [0.9, 1.5]}})
    store.install(first)
    with pytest.raises(RuntimeError, match="is installed"):
        store.install(second)                      # rehearsed against v0000, but v0001 is installed now

    broken = store.scratch()
    write_ranges(broken, {"creep": {"speed_mps": [0.0, 99.0]}})     # outside the envelope
    with pytest.raises(ValueError, match="envelope"):
        store.install(broken)
    assert store.versions() == ["v0000", "v0001"]


# ----------------------------------------------------------------------------- candidate
def test_candidate_rules():
    pred = Prediction("heading_error_deg", "decrease", where="enter", by=2.0)
    assert pred.holds(before=12.0, after=9.0) and not pred.holds(before=12.0, after=11.0)
    with pytest.raises(ValueError):
        Candidate("lane_bypass", "param", "v0000", change={"settle_s": 1.5})        # no prediction
    with pytest.raises(ValueError):
        Candidate("lane_bypass", "range", "v0000", prediction=pred)                # range carries none
    with pytest.raises(ValueError):
        Candidate("lane_bypass", "guard", "v0000", prediction=pred)                # which guard?
    c = Candidate("lane_bypass", "param", "v0000", change={"settle_s": 1.5}, prediction=pred)
    assert Candidate.from_json(json.loads(json.dumps(c.to_json()))) == c


# ----------------------------------------------------------------------------- ledger
FAILURE = Failure(id="0923/Base_Construction_0021@608", episode="Base_Construction_0021", source="0923",
                  primitive="lane_bypass", symptom="lag_then_abort", frame=608)
PRED = Prediction("heading_error_deg", "decrease", where="enter", by=2.0)


def trial(index=0, **change):
    return Trial(Candidate("lane_bypass", "param", "v0000", change=change or {"settle_s": 1.5},
                           prediction=PRED), index=index)


def test_record_round_trip_and_reload(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    x = Evidence((EvidenceItem("trace", "episodes/Base_Construction_0021", {"max_lag_m": 5.0}),))
    tid = ledger.choose(FAILURE, x, trial(), round=0)
    assert len(ledger) == 0 and ledger.open_trials() == [tid]
    ledger.close(tid, Outcome("refuted", prediction_held=False, rollouts=12))

    again = Ledger(tmp_path / "ledger.jsonl")
    (rec,) = again.records()
    assert rec.failure == FAILURE and rec.evidence == x and rec.evidence.digest == x.digest
    assert rec.trial == trial() and rec.outcome.kind == "refuted" and not rec.outcome.installed
    again.verify()


def test_evidence_cannot_cite_a_trial_that_has_not_ended(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    x = Evidence((EvidenceItem("trace", "episodes/Base_Construction_0021"),))
    first = ledger.choose(FAILURE, x, trial(0), round=0)
    with pytest.raises(LedgerError, match="no outcome yet"):
        ledger.choose(FAILURE, x.plus(EvidenceItem("trial", first)), trial(1, settle_s=2.0), round=0)
    ledger.close(first, Outcome("confirmed_insufficient", prediction_held=True, partial=True))
    second = ledger.choose(FAILURE, x.plus(EvidenceItem("trial", first, {"kind": "confirmed_insufficient"})),
                           trial(1, settle_s=2.0), round=0)
    ledger.close(second, Outcome("installed", prediction_held=True, version="v0001"))
    assert [r.trial.index for r in ledger.records(failure=FAILURE.id)] == [0, 1]
    ledger.verify()


def test_outcome_must_agree_with_the_prediction(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    tid = ledger.choose(FAILURE, Evidence(), trial(), round=0)
    with pytest.raises(ValueError):
        Outcome("installed", prediction_held=False)
    with pytest.raises(LedgerError, match="prediction_held"):
        ledger.close(tid, Outcome("installed"))            # the candidate has a prediction
    ledger_b = Ledger(tmp_path / "b.jsonl")                 # unmeasurable prediction: rejected, held unknown
    ledger_b.close(ledger_b.choose(FAILURE, Evidence(), trial(), round=0), Outcome("rejected"))
    ledger.close(tid, Outcome("range_collapse", rollouts=40))
    with pytest.raises(LedgerError, match="already has an outcome"):
        ledger.close(tid, Outcome("range_collapse"))


def test_rounds_and_fork(tmp_path):
    ledger = Ledger(tmp_path / "a.jsonl")
    for rnd in (0, 0, 1):
        ledger.close(ledger.choose(FAILURE, Evidence(), trial(), round=rnd),
                     Outcome("refuted", prediction_held=False))
    assert len(ledger.records(before_round=1)) == 2 and len(ledger.records(round=1)) == 1
    child = ledger.fork(tmp_path / "b.jsonl")
    child.close(child.choose(FAILURE, Evidence(), trial(), round=2), Outcome("refuted", prediction_held=False))
    assert len(child) == 4 and len(Ledger(tmp_path / "a.jsonl")) == 3


def test_editing_an_earlier_entry_breaks_the_chain(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path)
    ledger.close(ledger.choose(FAILURE, Evidence(), trial(), round=0), Outcome("refuted", prediction_held=False))
    lines = path.read_text().splitlines()
    assert '"symptom":"lag_then_abort"' in lines[0]
    lines[0] = lines[0].replace("lag_then_abort", "something_else")
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(LedgerError, match="does not follow"):
        Ledger(path)
