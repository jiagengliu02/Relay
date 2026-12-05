"""The repairer I_t = (plays T_t, ranker phi_t, range policy psi_t), saved and loaded as one object.

    artifacts/repairer/I0000/      the initial repairer: no plays, an unfit ranker, an untrained policy
        plays.json  ranker.json  range_policy.pt  meta.json
    artifacts/repairer/I0001/ ...  refit from the ledger after round 0, and so on

What fixes a particular failure lives in the library; what is learned across
failures lives here.  The proposer M and the tools Q are not part of it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from relay.paths import ARTIFACTS
from relay.range.policy import RangePolicy
from relay.repairer.plays import PlayBook
from relay.structure.ranker import Ranker


@dataclass
class Repairer:
    plays: PlayBook
    ranker: Ranker
    policy: RangePolicy
    index: int = 0                           # t: how many rounds of the ledger it was refit from
    meta: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def initial(cls, seed: int = 0) -> "Repairer":
        """I_0: nothing learned yet."""
        return cls(PlayBook(), Ranker(), RangePolicy(seed=seed), 0, {"seed": seed})

    @property
    def name(self) -> str:
        return f"I{self.index:04d}"

    # -- how the three parts enter an investigation (baselines override these) ------------
    def investigate(self, failure, probe) -> list:
        """Run the matching plays' queries on the trace; returns the findings."""
        return self.plays.investigate(failure, probe)

    def rank(self, evidence, candidates, findings):
        """Order ``(candidate, proposer order)`` pairs for testing, best first."""
        support = {order: PlayBook.support(findings, cand) for cand, order in candidates}
        return self.ranker.rank(evidence, candidates, support=support)

    def refine(self, env, seed: int = 0):
        """Refine the range of the candidate under test."""
        from relay.range.policy import refine

        return refine(self.policy, env, seed)

    def brief(self, failure, ledger) -> str:
        """Extra text for the proposer (the learned repairer passes everything through its plays)."""
        return ""

    def save(self, directory: Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.plays.save(directory / "plays.json")
        self.ranker.save(directory / "ranker.json")
        self.policy.save(directory / "range_policy.pt")
        (directory / "meta.json").write_text(json.dumps({"index": self.index, **self.meta}, indent=1) + "\n")
        return directory

    @classmethod
    def load(cls, directory: Path) -> "Repairer":
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text())
        return cls(PlayBook.load(directory / "plays.json"), Ranker.load(directory / "ranker.json"),
                   RangePolicy.load(directory / "range_policy.pt"), int(meta.pop("index", 0)), meta)


class RepairerStore:
    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root or ARTIFACTS / "repairer")

    def path(self, index: int) -> Path:
        return self.root / f"I{index:04d}"

    def indices(self) -> List[int]:
        if not self.root.exists():
            return []
        return sorted(int(d.name[1:]) for d in self.root.iterdir()
                      if d.is_dir() and d.name[:1] == "I" and d.name[1:].isdigit())

    def save(self, repairer: Repairer) -> Path:
        return repairer.save(self.path(repairer.index))

    def load(self, index: Optional[int] = None) -> Repairer:
        """The repairer with this index (default: the latest; I_0 if none was saved)."""
        if index is None:
            known = self.indices()
            if not known:
                return Repairer.initial()
            index = known[-1]
        return Repairer.load(self.path(index))
