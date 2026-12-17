"""Append-only store of trials.

A trial is written in two entries.  ``choose`` is called *before* the trial
runs and freezes the evidence the choice was made on; ``close`` adds the
outcome when the trial ends.  The evidence of a record therefore contains
nothing observed after the trial was chosen, which is what lets a ranker or a
play be refit from the ledger without seeing the future.  Two checks keep that
true:

* evidence that cites an earlier trial is accepted only if that trial already
  has an outcome in the ledger;
* every entry carries the hash of the entry before it, so changing or removing
  an entry that others follow breaks the chain (the last entry has no follower
  and is not protected this way).

The file is JSON lines, one entry per line.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from relay.ledger.record import Evidence, Failure, Outcome, Record, Trial, canonical

GENESIS = "0" * 16


class LedgerError(RuntimeError):
    pass


def _entry_hash(line: str) -> str:
    return hashlib.sha256(line.encode()).hexdigest()[:16]


class Ledger:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._chosen: Dict[str, Dict[str, Any]] = {}
        self._outcome: Dict[str, Dict[str, Any]] = {}
        self._order: List[str] = []
        self._last = GENESIS
        if self.path.exists():
            self._read()

    # -- writing -------------------------------------------------------------------
    def choose(self, failure: Failure, evidence: Evidence, trial: Trial, *, round: int) -> str:
        """Record that ``trial`` was chosen for ``failure`` on ``evidence``; returns the trial id."""
        for item in evidence.items:
            if item.kind == "trial" and item.ref not in self._outcome:
                raise LedgerError(f"evidence cites trial {item.ref!r}, which has no outcome yet")
        trial_id = f"t{len(self._order):06d}"
        self._append({"entry": "chosen", "trial_id": trial_id, "round": int(round),
                      "failure": failure.to_json(), "evidence": evidence.to_json(),
                      "trial": trial.to_json()})
        return trial_id

    def close(self, trial_id: str, outcome: Outcome) -> Record:
        if trial_id not in self._chosen:
            raise LedgerError(f"unknown trial {trial_id!r}")
        if trial_id in self._outcome:
            raise LedgerError(f"trial {trial_id!r} already has an outcome")
        has_prediction = self._chosen[trial_id]["trial"]["candidate"]["prediction"] is not None
        given = outcome.prediction_held is not None
        # A prediction may go unchecked: the range collapsed before any rehearsal, or the
        # predicted quantity could not be measured on both sides (the trial is then rejected).
        unchecked_ok = outcome.kind in ("range_collapse", "rejected")
        if given and not has_prediction or has_prediction and not given and not unchecked_ok:
            raise LedgerError("prediction_held must be given exactly when the candidate carries a prediction")
        self._append({"entry": "outcome", "trial_id": trial_id, "outcome": outcome.to_json()})
        return self.record(trial_id)

    def _append(self, entry: Dict[str, Any]) -> None:
        entry = {**entry, "prev": self._last}
        line = canonical(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as fh:
            fh.write(line + "\n")
        self._index(entry, line)

    # -- reading -------------------------------------------------------------------
    def _read(self) -> None:
        with open(self.path) as fh:
            for n, raw in enumerate(fh, 1):
                line = raw.rstrip("\n")
                if not line:
                    continue
                entry = json.loads(line)
                if entry.get("prev") != self._last:
                    raise LedgerError(f"{self.path}:{n}: entry does not follow the one before it")
                self._index(entry, line)

    def _index(self, entry: Dict[str, Any], line: str) -> None:
        tid = entry["trial_id"]
        if entry["entry"] == "chosen":
            self._chosen[tid] = entry
            self._order.append(tid)
        else:
            self._outcome[tid] = entry
        self._last = _entry_hash(line)

    def record(self, trial_id: str) -> Record:
        c = self._chosen[trial_id]
        o = self._outcome.get(trial_id)
        return Record(trial_id=trial_id, round=c["round"], failure=Failure(**c["failure"]),
                      evidence=Evidence.from_json(c["evidence"]), trial=Trial.from_json(c["trial"]),
                      outcome=Outcome(**o["outcome"]) if o else None)

    def records(self, *, round: Optional[int] = None, before_round: Optional[int] = None,
                failure: Optional[str] = None, include_open: bool = False) -> List[Record]:
        """Records in the order the trials were chosen.

        ``before_round=t`` gives what a repairer refit for round ``t`` may read.
        """
        out = []
        for tid in self._order:
            c = self._chosen[tid]
            if round is not None and c["round"] != round:
                continue
            if before_round is not None and c["round"] >= before_round:
                continue
            if failure is not None and c["failure"]["id"] != failure:
                continue
            if not include_open and tid not in self._outcome:
                continue
            out.append(self.record(tid))
        return out

    def open_trials(self) -> List[str]:
        return [t for t in self._order if t not in self._outcome]

    def __len__(self) -> int:
        return len(self._outcome)

    def __iter__(self) -> Iterable[Record]:
        return iter(self.records())

    # -- integrity -------------------------------------------------------------------
    def verify(self) -> None:
        """Re-read the file and check the chain, the evidence digests and the order of citations."""
        fresh = Ledger(self.path)                  # raises on a broken chain
        closed_at: Dict[str, int] = {}
        chosen_at: Dict[str, int] = {}
        with open(self.path) as fh:
            for n, raw in enumerate(l for l in fh if l.strip()):
                entry = json.loads(raw)
                (chosen_at if entry["entry"] == "chosen" else closed_at)[entry["trial_id"]] = n
        for tid in fresh._order:
            ev = fresh._chosen[tid]["evidence"]
            if Evidence.from_json(ev).digest != ev["digest"]:
                raise LedgerError(f"{tid}: evidence does not match its digest")
            for item in ev["items"]:
                if item["kind"] == "trial" and closed_at.get(item["ref"], 1 << 60) > chosen_at[tid]:
                    raise LedgerError(f"{tid}: evidence cites {item['ref']}, which ended later")

    def fork(self, path: Path) -> "Ledger":
        """A separate ledger that starts as a copy of this one (shared starting ledger A)."""
        path = Path(path)
        if path.exists():
            raise LedgerError(f"{path} already exists")
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():                     # an empty ledger has no file yet
            shutil.copyfile(self.path, path)
        return Ledger(path)

    def prefix(self, path: Path, trials: int) -> "Ledger":
        """A separate ledger holding the first ``trials`` trials of this one, with their outcomes.

        Used to give two collectors the same number of trials before a child is
        fitted.  Trial ids are kept, so evidence that cites an earlier trial
        still resolves.
        """
        path = Path(path)
        if path.exists():
            raise LedgerError(f"{path} already exists")
        keep = self._order[:max(int(trials), 0)]
        missing = [t for t in keep if t not in self._outcome]
        if missing:
            raise LedgerError(f"trials without an outcome cannot be copied: {missing}")
        out = Ledger(path)
        wanted = set(keep)
        if not wanted:
            return out
        with open(self.path) as fh:                 # file order: a trial's outcome never precedes a citation of it
            for raw in fh:
                if not raw.strip():
                    continue
                entry = json.loads(raw)
                if entry["trial_id"] in wanted:
                    entry.pop("prev", None)
                    out._append(entry)
        return out

    def trial_count(self) -> int:
        """Trials chosen so far, open ones included."""
        return len(self._order)
