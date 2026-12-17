#!/usr/bin/env python
"""How often does the proxy's verifier agree with the vehicle's?

Every System 2 decision of a CARLA run logs, per offered primitive, the onboard
verifier's verdict (``first_action_evaluations``: eligible, PDMS score).  This
recomputes the verdict in the proxy at the same frame, with the same library
the run used, and reports the agreement:

    python tools/check_verifier.py carla:<run dir name> [--library library/v0000]

Writes ``<index dir>/verifier_agreement.{jsonl,md}``.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relay.library.store import load_library                            # noqa: E402
from relay.paths import LIBRARY_ROOT                                    # noqa: E402
from relay.sim.cases import Case, index_dir, library_name, run_of       # noqa: E402

_FRAME = re.compile(r"frame_(\d+)_attempt_\d+_recovery_plan\.json$")


def decisions(run: Path):
    """(episode, frame, harness primitive name, eligible, score) of every logged decision."""
    for path in sorted(glob.glob(str(run / "episodes" / "*" / "scenarios" / "*" / "recovery_select" / "*_recovery_plan.json"))):
        m = _FRAME.search(path)
        if not m:
            continue
        episode = Path(path).parents[3].name
        try:
            evals = json.loads(Path(path).read_text())["inference_result"].get("first_action_evaluations") or {}
        except (OSError, ValueError, KeyError):
            continue
        for name, ev in evals.items():
            yield episode, int(m.group(1)), name, bool(ev.get("eligible")), float(ev.get("pdms_score") or 0.0)


def check(args) -> None:
    from relay.sim.runner import _frame, _world, start_state
    from relay.sim import verifier as V

    run = run_of(args.source)
    lib = load_library(Path(args.library))
    rows = []
    for episode, frame, name, eligible, score in decisions(run):
        prim_name, values = library_name(name)
        if prim_name is None or prim_name not in lib.primitives:
            continue
        case = Case(episode, frame, prim_name, values, args.source)
        try:
            world = _world(case)
            fr, probe = _frame(case)
            start, speed = start_state(case, 0, "default", world.base.ego.speed_mps)
            ctx = V.context(world.perceived(0.0), fr, probe, start=start, speed=speed)
            scene = world.perceived(0.0).reframe(*start, speed_mps=speed)
            choice = V.choose(lib[prim_name], scene, {k: v for k, v in values.items()},
                              dict(lib.range_of(prim_name)), ctx)
            best = max((l.check.score for l in choice.leaves if l.check is not None), default=0.0)
            proxy_ok = choice.args is not None
        except Exception as exc:                                       # a scene that cannot be rebuilt
            rows.append({"episode": episode, "frame": frame, "primitive": name, "error": f"{type(exc).__name__}: {exc}"})
            continue
        rows.append({"episode": episode, "frame": frame, "primitive": name, "carla_eligible": eligible,
                     "carla_score": round(score, 3), "proxy_eligible": proxy_ok, "proxy_best_score": round(best, 3)})
    out = index_dir(args.source)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "verifier_agreement.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    ok = [r for r in rows if "error" not in r]
    table = collections.defaultdict(collections.Counter)
    for r in ok:
        stem = library_name(r["primitive"])[0]
        table[stem][(r["carla_eligible"], r["proxy_eligible"])] += 1
    lines = [f"# Proxy verifier vs onboard verifier ({args.source}, library {Path(args.library).name})", "",
             f"{len(ok)} verdicts compared ({len(rows) - len(ok)} scenes could not be rebuilt).", "",
             "| primitive | both pass | both reject | CARLA pass, proxy reject | CARLA reject, proxy pass | agreement |",
             "|---|---|---|---|---|---|"]
    total = collections.Counter()
    for stem in sorted(table):
        c = table[stem]
        total.update(c)
        n = sum(c.values())
        lines.append(f"| {stem} | {c[(True, True)]} | {c[(False, False)]} | {c[(True, False)]} | {c[(False, True)]} | "
                     f"{(c[(True, True)] + c[(False, False)]) / max(n, 1):.0%} |")
    n = sum(total.values())
    lines.append(f"| **all** | {total[(True, True)]} | {total[(False, False)]} | {total[(True, False)]} | "
                 f"{total[(False, True)]} | {(total[(True, True)] + total[(False, False)]) / max(n, 1):.0%} |")
    (out / "verifier_agreement.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="carla:<run dir name>")
    ap.add_argument("--library", default=str(LIBRARY_ROOT / "v0000"))
    check(ap.parse_args())


if __name__ == "__main__":
    main()
