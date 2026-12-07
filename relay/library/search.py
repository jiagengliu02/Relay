"""Where a primitive's arguments are chosen: a verifier-scored grid over its ranges.

In the evaluated harness System 2 does not pick numbers.  With ``temporal_tree_search`` on (the
harness configuration in use), the harness expands a small grid of argument profiles per
candidate primitive (``temporal_tree_budget_per_primitive = 18`` leaves),
materializes each, scores it with the PDMS verifier, and keeps the best leaf
that passes; System 2 only picks among the primitives that have such a leaf and
is told to copy its numbers.  The plan that is executed is the cached plan of
that leaf.

So a primitive's *range* is the box this grid is laid over, and range
evolution changes where the vehicle searches.  The same grid is used on both
sides: :mod:`relay.library.bridge` hands it to the harness in place of the
harness's own tree, and :mod:`relay.sim.verifier` searches it in the proxy.

The grid follows the harness's construction (``build_temporal_profile_tree``):
every continuous argument takes the values (middle, low, high) of its range,
the all-middle profile comes first, then every one-argument deviation, then the
remaining combinations by increasing total distance from the middle; the list
is cut at the budget.
"""
from __future__ import annotations

import itertools
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from relay.library.spec import Arg, Primitive

TREE_BUDGET = 18                 # temporal_tree_budget_per_primitive in the harness config


def _axis(lo: float, hi: float) -> Tuple[float, ...]:
    mid = 0.5 * (lo + hi)
    out: List[float] = []
    for v in (mid, lo, hi):
        if not any(abs(v - u) <= 1e-9 for u in out):
            out.append(float(v))
    return tuple(out)


def grid(primitive: Primitive, ranges: Optional[Mapping[str, Any]] = None,
         budget: int = TREE_BUDGET) -> List[Dict[str, float]]:
    """Continuous-argument profiles of ``primitive`` over ``ranges`` (its own when omitted), nominal first."""
    ranges = dict(ranges or {})
    args = [a for a in primitive.args if isinstance(a, Arg)]
    axes = [(a.name, _axis(*(tuple(ranges[a.name]) if a.name in ranges else a.range))) for a in args]
    if not axes:
        return [{}]
    nominal = {name: values[0] for name, values in axes}
    seeded = [dict(nominal)]
    for name, values in axes:
        for v in values[1:]:
            seeded.append({**nominal, name: v})
    ranked = sorted(itertools.product(*[range(len(v)) for _, v in axes]),
                    key=lambda idx: (sum(idx), max(idx), idx))
    out: List[Dict[str, float]] = []
    seen = set()
    combos = [{axes[i][0]: axes[i][1][k] for i, k in enumerate(idx)} for idx in ranked]
    for profile in seeded + combos:
        key = tuple(round(profile[name], 9) for name, _ in axes)
        if key in seen:
            continue
        seen.add(key)
        out.append(profile)
        if len(out) >= max(1, int(budget)):
            break
    return out


def pick(leaves: Sequence[Tuple[Dict[str, Any], float, bool]]) -> Optional[int]:
    """Index of the leaf the harness keeps: the highest score among accepted leaves, earliest on a tie."""
    best: Optional[int] = None
    for i, (_profile, score, accepted) in enumerate(leaves):
        if accepted and (best is None or score > leaves[best][1]):
            best = i
    return best
