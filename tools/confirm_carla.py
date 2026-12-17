#!/usr/bin/env python
"""Confirm an installed library version in CARLA (the proxy only proposes; the simulator decides).

    python tools/confirm_carla.py prepare --name proxy --version v0003 --gpus 0 1
        writes two run directories (the version's parent and the version) for the routes the
        version's repairs came from, and prints the commands.  Nothing is started.
    python tools/confirm_carla.py launch --job <run_dir>/relay_job.json --yes
        starts one prepared job (needs GPUs, CARLA and ANTHROPIC_API_KEY for System 2).
    python tools/confirm_carla.py judge --current <run_dir> --candidate <run_dir> --target <episode> ...
        applies the install rule to the two finished runs.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evolve import open_run                                   # noqa: E402

from relay.sim.carla_runner import CarlaJob, CarlaRunner, confirm   # noqa: E402


def repaired_episodes(store, ledger, version: str):
    """Routes whose failures led to ``version`` or to one of its ancestors."""
    lineage = set(store.lineage(version))
    return sorted({r.failure.episode for r in ledger.records() if r.outcome.version in lineage})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--name", default="proxy")
    p.add_argument("--version", default=None, help="library version to confirm (default: the installed one)")
    p.add_argument("--against", default=None, help="reference version (default: the first version, E_0)")
    p.add_argument("--episodes", nargs="*", default=None, help="extra routes to run as regression routes")
    p.add_argument("--gpus", nargs="+", type=int, default=[0])
    b = sub.add_parser("baseline", help="one library version on chosen routes (e.g. v0000 before any repair)")
    b.add_argument("--library", default=str(Path(__file__).resolve().parents[1] / "library" / "v0000"))
    b.add_argument("--episodes", nargs="+", required=True)
    b.add_argument("--gpus", nargs="+", type=int, default=[0])
    b.add_argument("--instances-per-gpu", type=int, default=1)
    b.add_argument("--base-port", type=int, default=29200)
    b.add_argument("--backend", default=None, help="System 2 backend override (anthropic | claude_cli)")
    b.add_argument("--model", default=None, help="System 2 model override")
    b.add_argument("--effort", default=None, help="System 2 effort override")
    b.add_argument("--label", default="baseline")
    b.add_argument("--set", nargs="*", default=[], metavar="PATH=VALUE",
                   help="config overrides by dotted path, e.g. agenticdriving.stop_sign.timeout_sec=30")
    l = sub.add_parser("launch")
    l.add_argument("--job", required=True)
    l.add_argument("--yes", action="store_true")
    j = sub.add_parser("judge")
    j.add_argument("--current", required=True)
    j.add_argument("--candidate", required=True)
    j.add_argument("--target", nargs="+", required=True)
    args = ap.parse_args()

    if args.cmd == "prepare":
        run, store, ledger, _ = open_run(args.name)
        version = args.version or store.head
        against = args.against or store.versions()[0]
        target = repaired_episodes(store, ledger, version)
        episodes = sorted(set(target) | set(args.episodes or []))
        if not episodes:
            sys.exit(f"{version} carries no repair recorded in the ledger of run {args.name!r}")
        jobs = CarlaRunner(gpus=tuple(args.gpus), root=run / "carla").prepare_pair(
            store.path(against), store.path(version), episodes, f"{against}_vs_{version}")
        print(f"target routes ({len(target)}): {' '.join(target)}")
        for job in jobs:
            env = " ".join(f"{k}={shlex.quote(v)}" for k, v in job.env.items())
            print(f"\n# {job.run_dir}\ncd {job.run_dir.parent} && env {env} \\\n  {shlex.join(job.command)}")
    elif args.cmd == "baseline":
        system2 = {k: v for k, v in (("backend", args.backend), ("model_id", args.model),
                                     ("claude_effort", args.effort)) if v}
        import yaml

        overrides = {k: yaml.safe_load(v) for k, v in (item.split("=", 1) for item in args.set)}
        runner = CarlaRunner(gpus=tuple(args.gpus), instances_per_gpu=args.instances_per_gpu,
                             base_port=args.base_port, tm_base=args.base_port + 200, system2=system2,
                             overrides=overrides)
        job = runner.prepare(Path(args.library), args.episodes, args.label)
        print(f"prepared {job.run_dir}\nlaunch: python tools/confirm_carla.py launch --job {job.run_dir / 'relay_job.json'} --yes")
    elif args.cmd == "launch":
        if not args.yes:
            sys.exit("this starts CARLA and calls the model for System 2; pass --yes to go ahead")
        data = json.loads(Path(args.job).read_text())
        job = CarlaJob(Path(args.job).parent, data["command"], data["env"], data["episodes"], data["library"])
        proc = CarlaRunner().launch(job)
        print(f"started pid {proc.pid}; log {job.run_dir / 'supervisor.log'}")
    else:
        verdict = confirm(Path(args.current), Path(args.candidate), args.target)
        print(json.dumps({"kind": verdict.kind, "checks": verdict.checks, "metrics": verdict.metrics,
                          "note": verdict.note}, indent=1))


if __name__ == "__main__":
    main()
