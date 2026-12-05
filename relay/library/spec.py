"""A recovery primitive: a graph of steps linked by guarded transitions.

One Python file defines one primitive.  It contains

* ``Arg`` / ``Choice`` declarations: what System 2 chooses per invocation, each
  with the *range* it may choose from (edited by range evolution) and the
  physical *envelope* the range can never leave;
* ``PARAMS``: structural constants of the maneuver (edited by structure
  evolution only);
* step functions ``step(ro, scene, a, p)`` that append motion to a rollout;
* guard functions ``guard(ro, scene, a, p) -> bool``;
* a ``Primitive`` whose edges connect the steps.

Semantics of the graph:

* Execution starts at ``START``.  From a node, the outgoing edges are tried in
  the order they are listed and the first whose guard holds is taken (an edge
  without a guard always holds).  If no edge holds the primitive aborts.
* Taking an edge to a step runs it; reaching ``EXIT`` hands control back, and
  reaching ``ABORT`` returns the planning step to harness routing.
* A primitive is *applicable* in a scene when some edge out of ``START`` holds.
* An ``interrupt`` edge is checked while its source step is running (every plan
  row) and cuts the step short when its guard holds.
* A step may loop onto itself (wait until a gap opens, pass until clear): its
  guards are simply evaluated again after each pass through the step.

Guards read only the rollout state and the onboard scene, so the same guard is
used to predict a transition when the plan is made and to decide it when the
vehicle gets there.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

START = "START"
EXIT = "EXIT"
ABORT = "ABORT"
_TERMINALS = (START, EXIT, ABORT)

StepFn = Callable[..., None]
GuardFn = Callable[..., bool]
Node = Union[str, StepFn]


def node_name(node: Node) -> str:
    return node if isinstance(node, str) else node.__name__


@dataclass(frozen=True)
class Arg:
    """A continuous argument chosen by System 2 within ``range``."""

    name: str
    unit: str
    range: Tuple[float, float]        # b_p: where System 2 may choose (range evolution edits this)
    envelope: Tuple[float, float]     # U_p: physical limits the range is projected onto
    default: Optional[float] = None   # used when System 2 gives no value; midpoint if None
    doc: str = ""

    def __post_init__(self) -> None:
        lo, hi = self.range
        elo, ehi = self.envelope
        if not (elo <= lo <= hi <= ehi):
            raise ValueError(f"{self.name}: range {self.range} must lie inside envelope {self.envelope}")

    def resolve(self, value: Optional[float], range_: Optional[Tuple[float, float]] = None) -> float:
        lo, hi = range_ or self.range
        if value is None:
            value = self.default if self.default is not None else 0.5 * (lo + hi)
        return float(min(hi, max(lo, float(value))))


@dataclass(frozen=True)
class Choice:
    """A categorical argument (for example the side of a lateral maneuver)."""

    name: str
    options: Tuple[str, ...]          # everything the primitive implements
    allowed: Optional[Tuple[str, ...]] = None   # subset System 2 may pick; all options if None
    default: Optional[str] = None
    doc: str = ""

    def resolve(self, value: Optional[str], allowed: Optional[Sequence[str]] = None) -> str:
        allowed = tuple(allowed or self.allowed or self.options)
        if value is None:
            value = self.default if self.default in allowed else allowed[0]
        if value not in allowed:
            raise ValueError(f"{self.name}={value!r} not in {allowed}")
        return str(value)


ArgSpec = Union[Arg, Choice]


@dataclass(frozen=True)
class Edge:
    src: Node
    dst: Node
    guard: Optional[GuardFn] = None
    interrupt: bool = False
    note: str = ""                    # reason reported when the edge leads to ABORT

    @property
    def src_name(self) -> str:
        return node_name(self.src)

    @property
    def dst_name(self) -> str:
        return node_name(self.dst)

    @property
    def guard_name(self) -> str:
        return "always" if self.guard is None else self.guard.__name__


@dataclass
class Primitive:
    name: str
    doc: str
    args: Sequence[ArgSpec]
    params: Mapping[str, Any]
    edges: Sequence[Edge]
    steps: Dict[str, StepFn] = field(init=False)

    def __post_init__(self) -> None:
        self.steps = {}
        for e in self.edges:
            for node in (e.src, e.dst):
                if isinstance(node, str):
                    if node not in _TERMINALS:
                        raise ValueError(f"{self.name}: unknown terminal {node!r}; pass the step function")
                else:
                    known = self.steps.setdefault(node.__name__, node)
                    if known is not node:
                        raise ValueError(f"{self.name}: two steps named {node.__name__!r}")
            if e.src in (EXIT, ABORT):
                raise ValueError(f"{self.name}: {e.src} cannot have outgoing edges")
            if e.dst == START:
                raise ValueError(f"{self.name}: START cannot be a destination")
            if e.interrupt and isinstance(e.src, str):
                raise ValueError(f"{self.name}: only a step can be interrupted")
        if not self.out(START):
            raise ValueError(f"{self.name}: no edge leaves START")
        names = [a.name for a in self.args]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.name}: duplicate argument names")
        for name in self.steps:
            if not any(e.src_name == name and not e.interrupt for e in self.edges):
                raise ValueError(f"{self.name}: step {name!r} has no way out")

    # -- graph ---------------------------------------------------------------
    def out(self, node: Node, interrupt: bool = False) -> List[Edge]:
        name = node_name(node)
        return [e for e in self.edges if e.src_name == name and e.interrupt == interrupt]

    # -- arguments -------------------------------------------------------------
    def bind(self, values: Optional[Mapping[str, Any]] = None,
             ranges: Optional[Mapping[str, Any]] = None) -> SimpleNamespace:
        """Resolve System 2's choice into concrete arguments, clipped to the ranges.

        ``ranges`` overrides the ranges declared in the file (the installed b_p).
        """
        values = dict(values or {})
        ranges = dict(ranges or {})
        unknown = set(values) - {a.name for a in self.args}
        if unknown:
            raise ValueError(f"{self.name}: unknown arguments {sorted(unknown)}")
        out = {}
        for a in self.args:
            out[a.name] = a.resolve(values.get(a.name), ranges.get(a.name))
        return SimpleNamespace(**out)

    def p(self, overrides: Optional[Mapping[str, Any]] = None) -> SimpleNamespace:
        merged = dict(self.params)
        for k, v in (overrides or {}).items():
            if k not in merged:
                raise ValueError(f"{self.name}: unknown parameter {k!r}")
            merged[k] = v
        return SimpleNamespace(**merged)

    def signature(self, ranges: Optional[Mapping[str, Any]] = None) -> str:
        """Menu line shown to System 2."""
        ranges = dict(ranges or {})
        parts = []
        for a in self.args:
            if isinstance(a, Choice):
                allowed = ranges.get(a.name) or a.allowed or a.options
                parts.append(f"{a.name}={'|'.join(allowed)}")
            else:
                lo, hi = ranges.get(a.name) or a.range
                parts.append(f"{a.name}=[{lo:g}, {hi:g}] {a.unit}")
        return f"{self.name}({', '.join(parts)}): {self.doc}"
