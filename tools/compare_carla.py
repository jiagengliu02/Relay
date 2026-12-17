#!/usr/bin/env python
"""Compare two CARLA runs of the same routes route by route (e.g. library v0000 vs v0001).

    python tools/compare_carla.py <run A> <run B> [--targets EPISODE ...] [--out report.md]

Runs are directories under artifacts/carla (or absolute paths).  Reports success
rate and driving score of both runs on the routes both finished, the routes
whose outcome flipped, and an exact McNemar test on the flips.  ``--targets``
(the routes the repairs were made for) are reported separately from the rest.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relay.e0.index import load_outcomes          # noqa: E402
from relay.paths import ARTIFACTS                  # noqa: E402


def _run(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() or path.exists() else ARTIFACTS / "carla" / p


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided p of b vs c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def block(title, eps, a, b) -> list:
    if not eps:
        return [f"## {title}", "", "(no routes)", ""]
    sa = sum(a[e].success for e in eps)
    sb = sum(b[e].success for e in eps)
    ds_a = sum(a[e].driving_score for e in eps) / len(eps)
    ds_b = sum(b[e].driving_score for e in eps) / len(eps)
    fixed = sorted(e for e in eps if not a[e].success and b[e].success)
    broken = sorted(e for e in eps if a[e].success and not b[e].success)
    lines = [f"## {title} ({len(eps)} routes)", "",
             "| | A | B |", "|---|---|---|",
             f"| success | {sa} ({sa / len(eps):.1%}) | {sb} ({sb / len(eps):.1%}) |",
             f"| mean driving score | {ds_a:.1f} | {ds_b:.1f} |", "",
             f"failed in A, succeeded in B: {len(fixed)}; succeeded in A, failed in B: {len(broken)}; "
             f"exact McNemar p = {mcnemar(len(fixed), len(broken)):.3f}", ""]
    for name, group in (("fixed (A fail -> B success)", fixed), ("broken (A success -> B fail)", broken)):
        if group:
            lines.append(f"{name}:")
            lines += [f"- {e}: {a[e].category} -> {b[e].category}" for e in group]
            lines.append("")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--targets", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ra, rb = _run(args.a), _run(args.b)
    a = {o.episode: o for o in load_outcomes(ra) if o.episode}
    b = {o.episode: o for o in load_outcomes(rb) if o.episode}
    common = sorted(set(a) & set(b))
    targets = sorted(set(args.targets) & set(common))
    rest = [e for e in common if e not in set(targets)]
    lines = [f"# CARLA comparison", "", f"A: {ra.name}", f"B: {rb.name}", "",
             f"{len(common)} routes finished in both ({len(a)} in A, {len(b)} in B).", ""]
    lines += block("All routes", common, a, b)
    if args.targets:
        lines += block("Target routes (the repairs were made for these)", targets, a, b)
        lines += block("Other routes (regression)", rest, a, b)
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
