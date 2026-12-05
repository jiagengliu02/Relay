"""A candidate change to the primitive library, as written by the proposer M.

A candidate has the form ``(p, step, operation, change, prediction)`` and names
the library version it was written against, so it can be rehearsed and reverted
on its own.  The operations are the edits the paper allows:

=============  ==============================================================
``param``      change a structural constant in the primitive's ``PARAMS``
``guard``      revise a transition condition (the body of one guard function)
``step``       rewrite the script of one step (the body of one step function)
``new``        add a primitive, with explicit applicability and execution guards
``range``      leave the graph unchanged; only the argument ranges are refined
=============  ==============================================================

Every operation except ``range`` carries a prediction: a measurement on the
rehearsal traces that would refute the diagnosis behind the change.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Mapping, Optional

OPERATIONS = ("param", "guard", "step", "new", "range")
DIRECTIONS = ("decrease", "increase")


@dataclass(frozen=True)
class Prediction:
    """``quantity`` measured at ``where`` moves in ``direction`` by at least ``by``.

    ``quantity`` names a measurement of the trace tools (for example
    ``heading_error_deg``); ``where`` names the step at whose end it is read,
    or is empty for a whole-maneuver quantity.
    """

    quantity: str
    direction: str
    where: str = ""
    by: float = 0.0
    statement: str = ""          # the proposer's sentence, for the record

    def __post_init__(self) -> None:
        if self.direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}, got {self.direction!r}")
        if self.by < 0.0:
            raise ValueError("'by' is a magnitude and cannot be negative")

    def holds(self, before: float, after: float) -> bool:
        """Whether the measurement moved as predicted between parent and candidate."""
        change = after - before
        return change <= -self.by if self.direction == "decrease" else change >= self.by


@dataclass(frozen=True)
class Candidate:
    primitive: str
    operation: str
    parent: str                              # library version the change applies to
    step: str = ""                           # step or guard the change touches ("" for param / new / range)
    change: Mapping[str, Any] = field(default_factory=dict)   # operation-specific payload
    prediction: Optional[Prediction] = None
    rationale: str = ""                      # the diagnosed cause this candidate commits to

    def __post_init__(self) -> None:
        if self.operation not in OPERATIONS:
            raise ValueError(f"operation must be one of {OPERATIONS}, got {self.operation!r}")
        if self.operation == "range" and self.prediction is not None:
            raise ValueError("a range-only candidate carries no prediction")
        if self.operation != "range" and self.prediction is None:
            raise ValueError(f"a {self.operation!r} candidate needs a prediction")
        if self.operation in ("guard", "step") and not self.step:
            raise ValueError(f"a {self.operation!r} candidate must name the function it rewrites")

    def to_json(self) -> Dict[str, Any]:
        out = asdict(self)
        out["change"] = dict(self.change)
        return out

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Candidate":
        data = dict(data)
        pred = data.pop("prediction", None)
        return cls(prediction=Prediction(**pred) if pred else None, **data)
