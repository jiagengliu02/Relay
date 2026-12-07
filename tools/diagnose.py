#!/usr/bin/env python
"""Diagnose a CARLA evaluation of a library version (step 2 of an iteration: find and cluster failures).

    python tools/diagnose.py --run artifacts/carla/<eval run> --eval-id E0000 --library v0000
    python tools/diagnose.py --run ... --episodes 0015 0020 --workers 2
    python tools/diagnose.py --run ... --previous-clusters <earlier diagnosis>/clusters.json

Each episode is investigated by the coding model (default Claude Opus 5.5, effort medium, through the signed-in
``claude`` CLI) with read-only tools and ``relay.diagnose.evidence``; then all events are clustered.  Output goes to
``<run>/diagnosis/<eval>_<model>_<effort>_<time>/`` (see relay/diagnose/run.py for the layout).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relay.diagnose.run import Config, diagnose        # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="CARLA evaluation run directory")
    ap.add_argument("--reparse", default=None, help="rebuild the outputs of an earlier diagnosis from its transcripts")
    ap.add_argument("--eval-id", default="E0000")
    ap.add_argument("--library", default="v0000")
    ap.add_argument("--episodes", nargs="*", default=None, help="4-digit ids (default: every scored episode)")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--model", default=Config.model)
    ap.add_argument("--effort", default=Config.effort)
    ap.add_argument("--workers", type=int, default=Config.workers)
    ap.add_argument("--out", default=None)
    ap.add_argument("--previous-clusters", default=None)
    args = ap.parse_args()
    if args.reparse:
        from relay.diagnose.run import reparse

        m = reparse(Path(args.reparse))
        print(f"reparsed {args.reparse}: clusters ok={m['calls'].get('clusters', {}).get('ok')}, {m['failures']} failure events")
        return
    if not args.run:
        ap.error("--run is required")
    cfg = Config(model=args.model, effort=args.effort, library=args.library, eval_id=args.eval_id, workers=args.workers)
    from relay.diagnose.evidence import episode_ids

    eps = [e for e in (args.episodes or episode_ids(Path(args.run))) if e not in set(args.exclude)]
    diagnose(Path(args.run), Path(args.out) if args.out else None, eps, cfg,
             Path(args.previous_clusters) if args.previous_clusters else None)


if __name__ == "__main__":
    main()
