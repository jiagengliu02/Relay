"""Convert a legacy CARLA run directory to the v2 episode layout (relay/sim/layout.py).

    python tools/migrate_episode_layout.py RUN            # dry run: print what would move
    python tools/migrate_episode_layout.py RUN --apply    # do it

Everything is moved (rename on the same filesystem), never copied-and-dropped,
except predictions/NNNNN.json: those are merged into trace/predictions.jsonl
and deleted only after the merged file has been read back and compared.
Absolute paths inside the moved JSON/JSONL files are rewritten to the new
locations. The run-wide legacy relay_trace/primitives.jsonl has no episode
column and cannot be split; it is left where it is.

Do not run while anything reads or writes the run (an evaluation, a diagnosis).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

VLM_TASKS = ("recovery_select", "recovery_explain", "semantic_takeover", "stop_sign",
             "stationary_vru_review", "perception_disagreement")
# Supervisor attempt archives (slots/slotN/attempts/<k>/) -> episodes/<name>/attempts/<j>/.
# The offset says which slot attempt a file belongs to: the evaluator log of
# attempt k-1 is archived when attempt k starts, the interrupted result of
# attempt k is archived into k itself.
ATTEMPT_FILES = {  # pattern: (name in the episode attempt dir, attempt offset)
    "previous_{rid}_shard0.log": ("logs/evaluator.log", -1),
    "interrupted_{rid}_res.json": ("result.json", 0),
}


class Plan:
    def __init__(self, apply: bool):
        self.apply = apply
        self.moves: List[Tuple[Path, Path]] = []
        self.notes: List[str] = []
        self.aliases: Dict[str, str] = {}    # symlinked spelling of a path -> canonical
        self.rewrites: Dict[str, str] = {}   # old absolute path -> new
        self.handled: set = set()            # sources already planned (dry run keeps them on disk)

    def move(self, src: Path, dst: Path) -> None:
        self.handled.add(src)
        if not src.exists():
            return
        if dst.exists():
            raise FileExistsError(f"refusing to overwrite {dst}")
        self.moves.append((src, dst))
        self.rewrites[str(src)] = str(dst)
        if self.apply:
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.rename(src, dst)


def _scenario_dir(ep: Path) -> Path | None:
    dirs = sorted((ep / "scenarios").glob("RouteScenario_*"))
    if len(dirs) > 1:
        raise RuntimeError(f"{ep}: more than one scenario dir {dirs}")
    return dirs[0] if dirs else None


def merge_predictions(src_dir: Path, dst: Path, plan: Plan) -> None:
    files = sorted(src_dir.glob("*.json"))
    if not files:
        return
    plan.notes.append(f"{src_dir} : {len(files)} files -> {dst}")
    if not plan.apply:
        return
    rows = [json.loads(f.read_text()) for f in files]
    rows.sort(key=lambda r: int(r["frame_index"]))
    if dst.exists():
        raise FileExistsError(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".jsonl.tmp")
    with open(tmp, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    back = [json.loads(line) for line in tmp.read_text().splitlines()]
    if back != rows:
        tmp.unlink()
        raise RuntimeError(f"merged predictions of {src_dir} do not read back identically")
    os.rename(tmp, dst)
    for f in files:
        f.unlink()
    src_dir.rmdir()


def migrate_episode(run: Path, name: str, plan: Plan) -> None:
    ep = run / "episodes" / name
    rid = name.rsplit("_", 1)[-1]
    if (ep / "result.json").exists() or (ep / "trace").exists():
        plan.notes.append(f"{name}: already v2, skipped")
        return
    # Old absolute paths also appear through each slot's episodes/ symlink.
    for slot in sorted((run / "slots").glob("slot*")):
        plan.aliases[str(slot / "episodes" / name)] = str(ep)

    # run-level files of this episode
    plan.move(run / "res" / f"{rid}_res.json", ep / "result.json")
    plan.move(run / "res" / f"{rid}_res.sim_limit.json", ep / "result.sim_limit.json")
    logs = sorted((run / "slots").glob(f"slot*/logs/{rid}_shard0.log"), key=os.path.getmtime)
    for old in logs[:-1]:
        plan.notes.append(f"{name}: older duplicate log {old} left in place")
    if logs:
        plan.move(logs[-1], ep / "logs" / "evaluator.log")
        plan.move(logs[-1].with_name(f"{rid}_live.txt"), ep / "logs" / "evaluator_live.txt")

    # earlier, infrastructure-failed attempts archived by the supervisor
    by_attempt: Dict[Tuple[str, int], List[Tuple[Path, str]]] = {}
    for pattern, (dst, offset) in ATTEMPT_FILES.items():
        for p in (run / "slots").glob(f"slot*/attempts/*/{pattern.format(rid=rid)}"):
            key = (p.parent.parent.parent.name, int(p.parent.name) + offset)   # (slotN, attempt)
            by_attempt.setdefault(key, []).append((p, dst))
    order = sorted(by_attempt, key=lambda k: min(os.path.getmtime(p) for p, _ in by_attempt[k]))
    for j, key in enumerate(order, 1):
        for p, dst in by_attempt[key]:
            plan.move(p, ep / "attempts" / str(j) / dst)

    # agent-side files
    sdir = _scenario_dir(ep)
    if sdir is not None:
        plan.rewrites[str(sdir)] = str(ep)
        plan.rewrites[str(sdir / "predictions")] = str(ep / "trace" / "predictions.jsonl")
        plan.handled.add(sdir / "predictions")
        merge_predictions(sdir / "predictions", ep / "trace" / "predictions.jsonl", plan)
        plan.move(sdir / "perception_telemetry.jsonl", ep / "trace" / "perception.jsonl")
        plan.move(sdir / "perception_shadow.jsonl", ep / "trace" / "perception_shadow.jsonl")
        plan.move(sdir / "recordings", ep / "video")
        for task in VLM_TASKS:
            d = sdir / task
            if d.is_dir() and not any(d.iterdir()):
                plan.handled.add(d)
                plan.notes.append(f"{name}: empty {task}/ removed")
                if plan.apply:
                    d.rmdir()
            else:
                plan.move(d, ep / "vlm" / task)
        if (sdir / "logs").is_dir():
            plan.handled.add(sdir / "logs")
            for f in sorted((sdir / "logs").iterdir()):
                plan.move(f, ep / "logs" / f.name)
            if plan.apply:
                (sdir / "logs").rmdir()
        for f in sorted(sdir.iterdir()) if sdir.exists() else ():
            if f in plan.handled:
                continue
            plan.move(f, ep / f.name)              # run_info.json and anything unforeseen
            if f.name != "run_info.json":
                plan.notes.append(f"{name}: unexpected {f.name} moved to the episode root")
        if plan.apply:
            sdir.rmdir()
            (ep / "scenarios").rmdir()
    lock = ep / ".vlm_summary.json.lock"
    if lock.exists() and lock.stat().st_size == 0:
        plan.notes.append(f"{name}: stale empty lock file removed")
        if plan.apply:
            lock.unlink()


def _replace(text: str, pairs) -> str:
    for old, dst in pairs:
        text = text.replace(old + "/", dst + "/").replace(old + '"', dst + '"')
    return text


def rewrite_paths(ep: Path, plan: Plan) -> int:
    """Rewrite moved absolute paths inside the episode's JSON/JSONL text files:
    first symlinked spellings -> canonical, then old -> new, longest path first."""
    aliases = sorted(plan.aliases.items(), key=lambda kv: -len(kv[0]))
    moves = sorted(plan.rewrites.items(), key=lambda kv: -len(kv[0]))
    changed = 0
    for f in list(ep.rglob("*.json")) + list(ep.rglob("*.jsonl")):
        text = f.read_text()
        new = _replace(_replace(text, aliases), moves)
        if new != text:
            json.loads(new) if f.suffix == ".json" else [json.loads(x) for x in new.splitlines() if x.strip()]
            tmp = f.with_name(f.name + ".tmp")
            tmp.write_text(new)
            os.rename(tmp, f)
            changed += 1
    return changed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    run = args.run.resolve()
    names = json.loads((run / "episodes_requested.json").read_text())["episodes"]

    lock_path = run / "supervisor.lock"
    if lock_path.exists():
        with open(lock_path) as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sys.exit(f"{run}: a supervisor still holds supervisor.lock; is the run still going?")

    total_moves = 0
    for name in names:
        if not (run / "episodes" / name).is_dir():
            print(f"[skip] {name}: no episode directory")
            continue
        plan = Plan(args.apply)
        migrate_episode(run, name, plan)
        changed = rewrite_paths(run / "episodes" / name, plan) if args.apply else 0
        total_moves += len(plan.moves)
        print(f"== {name}: {len(plan.moves)} moves" + (f", {changed} files path-rewritten" if args.apply else ""))
        for src, dst in plan.moves:
            print(f"   {src.relative_to(run)}  ->  {dst.relative_to(run)}")
        for note in plan.notes:
            print(f"   note: {note}")

    res = run / "res"
    leftovers = sorted(p.name for p in res.iterdir()) if res.is_dir() else []
    if res.is_dir() and args.apply:
        if leftovers:
            print(f"[keep] res/ still holds {leftovers} (no matching requested episode)")
        else:
            res.rmdir()
    if (run / "relay_trace" / "primitives.jsonl").exists():
        print("[keep] relay_trace/primitives.jsonl: legacy run-wide trace without an episode column, not split")
    if args.apply:
        (run / "LAYOUT").write_text("v2\n")
    print(("applied" if args.apply else "dry run") + f": {total_moves} moves")
    return 0


if __name__ == "__main__":
    sys.exit(main())
