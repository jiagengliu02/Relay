"""One failure under investigation: its trace, and a record of every question asked about it.

The proposer does not call the tools in :mod:`relay.structure.tools_q`
directly.  It asks a :class:`Probe`, which answers from the trace and keeps
each (tool, arguments, result) as an evidence item.  Those items go into the
evidence ``x`` of the trials that follow, so the ledger shows what the
repairer had looked at when it chose.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from relay.ledger.record import EvidenceItem, digest
from relay.sim.trace import FailureTrace
from relay.structure import tools_q


class Probe:
    def __init__(self, trace: FailureTrace, library: Path, label: str = "failure") -> None:
        self.trace = trace
        self.library = Path(library)
        self.label = label                    # "failure", or "after <trial>" for a partially repaired vehicle
        self.queries: List[EvidenceItem] = []
        self._asked: Dict[str, Any] = {}

    @property
    def ref(self) -> str:
        return f"{self.trace.case.id}#{self.trace.library}"

    def trace_item(self) -> EvidenceItem:
        """The trace as evidence: its summary and step table."""
        return EvidenceItem("trace", self.ref, {"label": self.label, "summary": tools_q.summary(self.trace),
                                                "steps": tools_q.steps(self.trace)})

    def call(self, tool: str, **kwargs) -> Any:
        """Run a tool of Q on the trace and remember the answer as evidence."""
        key = f"{tool}:{digest(kwargs)}"
        if key not in self._asked:
            result = tools_q.call(self.trace, tool, **kwargs)
            self._asked[key] = result
            self.queries.append(EvidenceItem("query", f"{self.ref}/{key}",
                                             {"tool": tool, "args": dict(kwargs), "result": result}))
        return self._asked[key]

    def take_queries(self) -> List[EvidenceItem]:
        """Evidence items of the queries asked since the last call."""
        out, self.queries = self.queries, []
        return out

    def source(self, primitive: Optional[str] = None) -> str:
        """Source of a primitive in the library the trace was produced with (not privileged: it is the code)."""
        return (self.library / f"{primitive or self.trace.case.primitive}.py").read_text()


def lookup(result: Any, path: str) -> Any:
    """Read ``a.b.0.c`` out of a tool result; ``None`` if the path does not exist."""
    cur = result
    for part in [p for p in path.split(".") if p]:
        if isinstance(cur, Mapping):
            cur = cur.get(part)
        elif isinstance(cur, (list, tuple)) and part.lstrip("-").isdigit() and -len(cur) <= int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return None
    return cur
