#!/usr/bin/env python
"""Compare two libraries in CARLA from the same moment of earlier routes (prefix replay + hand-over).

For every start route of the source run (default: the v0000 full200 run) the world is
replayed with that run's own ego controls, under its own world setup (``old_world``),
up to H = 2 s before the recovery that failed (the last one committed before the
collision), or, when that one lies past the window in which the old world replays
exactly (EXACT_STEPS), before the first recovery; the stack (with library A or B)
warms up on the last 2 s and drives from H on. Each (route, library) pair is run
``--repeats`` times; what is left random after H (lidar's ground state, System 2's
answers) is what the repeats sample.

An arm *succeeds* when it has no collision until the end of its window and is not
stuck at that end (route completed, or the ego moved >= 5 m in the last 10 s). The
window ends 20 s after the source route's failure (at most 60 s after H), so a
success means the arm got past the place where the source run failed.

    python tools/handover_eval.py --name custobs_r1 --a library/v0000 --b artifacts/runs/x/library/v0001 \
        --episodes Base_CustomObstacles_0020,Base_CustomObstacles_0021 --repeats 8 \
        --slots 7:30500,7:32000,0:31000,0:33000,3:31500,3:33500
    python tools/handover_eval.py --name custobs_r1 --summary

Runs go to artifacts/carla/<name>/...; results to artifacts/handover/<name>/results.jsonl
(a rerun skips what is already there).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import queue
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relay.paths import ARTIFACTS, RELAY_ROOT                                # noqa: E402
from relay.sim import prefix_replay as px                                    # noqa: E402

SOURCE = "v0000_full200_opus55med_1204_231732"
# Settings of that run besides System 2 (relay_job.json "overrides").
SOURCE_OVERRIDES = {"agenticdriving.stop_sign.timeout_sec": 30, "agenticdriving.semantic_takeover.timeout_sec": 30}
WARMUP = 40
LEAD = 40                      # hand over this many steps before the recovery
EXACT_STEPS = 800              # old-world replays of v0000 routes are exact at least this long
AFTER_FAILURE = 400            # window: until 20 s after the source failure ...
MAX_WINDOW = 1200              # ... at most 60 s after the hand-over
COLLISIONS = ("collisions_vehicle", "collisions_layout", "collisions_pedestrian")


def start_of(episode: str, source: str = SOURCE, after_failure: int = AFTER_FAILURE,
             max_window: int = MAX_WINDOW) -> Dict[str, object]:
    """Hand-over step, window and replay controls of one route of the source run."""
    run = ARTIFACTS / "carla" / source
    index = ARTIFACTS / "sources" / f"carla_{source}"
    row = next(json.loads(l) for l in open(index / "segments.jsonl") if json.loads(l)["episode"] == episode)
    segs = row.get("segments") or []
    if not segs:
        raise ValueError(f"{episode}: no recovery in the source run")
    first_step = int(segs[0]["commit_frame"]) + 1                 # prediction frame f = agent step f + 1
    hits = [int(c["frame"]) + 1 for c in row.get("collisions") or [] if c.get("frame") is not None]
    end_step = min(hits) if hits else int(row.get("frames", 3600)) + 1
    before = [int(s["commit_frame"]) + 1 for s in segs if int(s["commit_frame"]) + 1 <= end_step]
    failed_step = before[-1] if hits and before else first_step
    anchor = failed_step if failed_step - LEAD <= EXACT_STEPS else first_step
    handover = max(1, anchor - LEAD)
    window_end = min(end_step, handover + max_window) + after_failure
    scen = next((run / "episodes" / episode / "scenarios").glob("RouteScenario_*"))
    n = len(list(scen.glob("predictions/*.json")))
    rid = episode.rsplit("_", 1)[1]
    logs = [p for p in glob.glob(str(run / f"slots/*/logs/{rid}_shard0.log"))
            if sum(1 for line in open(p, errors="ignore") if "sparsedrivev2_pid src=" in line) == n]
    if len(logs) != 1:
        raise ValueError(f"{episode}: {len(logs)} shard logs match its {n} predictions")
    return {"episode": episode, "handover": handover, "first_recovery_step": first_step,
            "failed_recovery_step": failed_step, "anchor": "failed" if anchor == failed_step else "first",
            "source_end_step": end_step, "window_end_step": window_end,
            "sim_limit_sec": int(math.ceil(window_end * 0.05)) + 1,
            "success_in_source": bool(row.get("success")), "scenario": str(scen), "shard_log": logs[0]}


def outcome(run_dir: Path) -> Dict[str, object]:
    res = px.route_result(run_dir)
    inf = res.get("infractions") or {}
    collided = sorted(k for k in COLLISIONS if inf.get(k))
    moved = None
    try:
        log = px.repro_log(run_dir)
        def ego(rec):
            return next(a for a in rec["actors"] if a[0] == rec.get("ego_id"))
        a, b = ego(log[max(0, len(log) - 201)]), ego(log[-1])
        moved = math.dist(a[2:4], b[2:4])
        steps = len(log)
    except Exception:                                    # noqa: BLE001
        steps = 0
    completed = str(res.get("status", "")).startswith(("Completed", "Perfect"))
    success = not collided and steps > 0 and (completed or (moved or 0.0) >= 5.0)
    return {"success": success, "collisions": collided, "status": res.get("status"), "steps": steps,
            "moved_last_10s_m": moved,
            "route_completion": (res.get("scores") or {}).get("score_route")}


def run_one(job: Dict[str, object], slot, name: str) -> Dict[str, object]:
    gpu, port = slot
    st = job["start"]
    controls = ARTIFACTS / "handover" / name / "controls" / f"{st['episode']}.jsonl"
    label = f"{name}/{st['episode']}_{job['arm']}_r{job['repeat']}"
    (ARTIFACTS / "carla" / name).mkdir(parents=True, exist_ok=True)
    cj = px.prepare(Path(job["library"]), st["episode"], label, gpu, port, port + 200, px.HANDOVER_AGENT,
                    {"REPLAY_CONTROLS": str(controls), "HANDOVER_STEP": str(st["handover"]),
                     "WARMUP_STEPS": str(WARMUP), **dict(job.get("env") or {})},
                    st["sim_limit_sec"], old_world=True, overrides=SOURCE_OVERRIDES)
    t0 = time.time()
    rc = px.run(cj)
    out = {"episode": st["episode"], "arm": job["arm"], "library": job["library"], "repeat": job["repeat"],
           "group": job["group"], "env": dict(job.get("env") or {}), "run": str(cj.run_dir), "exit": rc,
           "wall_sec": round(time.time() - t0),
           "handover": st["handover"], **outcome(cj.run_dir)}
    return out


def summary(name: str) -> None:
    path = ARTIFACTS / "handover" / name / "results.jsonl"
    rows = [json.loads(l) for l in open(path)] if path.exists() else []
    by: Dict[tuple, List[bool]] = {}
    for r in rows:
        by.setdefault((r["group"], r["episode"], r["arm"]), []).append(bool(r["success"]))
    episodes = sorted({(g, e) for g, e, _ in by})
    print(f"{'group':12s} {'route':40s} {'A':>7s} {'B':>7s}")
    tot: Dict[tuple, List[int]] = {}
    for g, e in episodes:
        a, b = by.get((g, e, "A"), []), by.get((g, e, "B"), [])
        print(f"{g:12s} {e:40s} {sum(a):>3d}/{len(a):<3d} {sum(b):>3d}/{len(b):<3d}")
        for arm, xs in (("A", a), ("B", b)):
            t = tot.setdefault((g, arm), [0, 0])
            t[0] += sum(xs)
            t[1] += len(xs)
    for g in sorted({g for g, _ in tot}):
        a, b = tot.get((g, "A"), [0, 0]), tot.get((g, "B"), [0, 0])
        print(f"{g:12s} {'total':40s} {a[0]:>3d}/{a[1]:<3d} {b[0]:>3d}/{b[1]:<3d}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--a", type=Path, help="library A (the installed one)")
    ap.add_argument("--b", type=Path, help="library B (the candidate)")
    ap.add_argument("--episodes", default="", help="target routes, comma-separated")
    ap.add_argument("--generalization", default="", help="held-out routes of the same category")
    ap.add_argument("--regression", default="", help="routes the source run succeeded on")
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--regression-repeats", type=int, default=2)
    ap.add_argument("--slots", default="7:30500,7:32000,0:31000,0:33000,3:31500,3:33500",
                    help="gpu:port of every parallel run (TM port = port + 200)")
    ap.add_argument("--a-env", action="append", default=[], metavar="KEY=VALUE",
                    help="extra environment for arm A's runs (repeatable)")
    ap.add_argument("--b-env", action="append", default=[], metavar="KEY=VALUE",
                    help="extra environment for arm B's runs (repeatable), e.g. RELAY_PERCEPTION_VELOCITY_CHECK=1")
    ap.add_argument("--after-failure", type=int, default=AFTER_FAILURE,
                    help="window: steps after the source failure (default 400 = 20 s)")
    ap.add_argument("--max-window", type=int, default=MAX_WINDOW,
                    help="window: at most this many steps after the hand-over, before --after-failure")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summary(args.name)
        return 0

    out_dir = ARTIFACTS / "handover" / args.name
    (out_dir / "controls").mkdir(parents=True, exist_ok=True)
    groups = [("target", args.episodes, args.repeats), ("general", args.generalization, args.repeats),
              ("regression", args.regression, args.regression_repeats)]
    starts = {}
    jobs = []
    for group, names, reps in groups:
        for ep in [e for e in names.split(",") if e]:
            st = start_of(ep, after_failure=args.after_failure, max_window=args.max_window)
            starts[ep] = st
            path = out_dir / "controls" / f"{ep}.jsonl"
            if not path.exists():
                ctl = px.controls_from_episode(Path(st["scenario"]), Path(st["shard_log"]))
                path.write_text("".join(json.dumps({"control": c}) + "\n" for c in ctl))
            for r in range(reps):
                for arm, lib in (("A", args.a), ("B", args.b)):
                    if lib is None:                       # one arm only (the other can follow later)
                        continue
                    jobs.append({"start": st, "arm": arm, "library": str(Path(lib).resolve()), "repeat": r,
                                 "group": group, "env": dict(kv.split("=", 1) for kv in (args.b_env if arm == "B" else args.a_env))})
    (out_dir / "starts.json").write_text(json.dumps(starts, indent=1) + "\n")
    (out_dir / "eval.json").write_text(json.dumps(vars(args), indent=1, default=str) + "\n")
    results = out_dir / "results.jsonl"
    done = set()
    if results.exists():
        done = {(r["episode"], r["arm"], r["repeat"]) for r in map(json.loads, open(results))}
    jobs = [j for j in jobs if (j["start"]["episode"], j["arm"], j["repeat"]) not in done]
    jobs.sort(key=lambda j: (j["repeat"], j["group"] != "target", j["start"]["episode"], j["arm"]))
    print(f"{len(jobs)} runs to do over {len(starts)} routes; {len(done)} already done", flush=True)

    q: "queue.Queue" = queue.Queue()
    for j in jobs:
        q.put(j)
    lock = threading.Lock()

    def worker(slot):
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            try:
                res = run_one(job, slot, args.name)
            except Exception as exc:                   # noqa: BLE001
                res = {"episode": job["start"]["episode"], "arm": job["arm"], "repeat": job["repeat"],
                       "group": job["group"], "error": repr(exc), "success": False}
            with lock:
                with open(results, "a") as f:
                    f.write(json.dumps(res) + "\n")
                print(f"[{time.strftime('%H:%M:%S')}] {res['episode']} {res['arm']} r{res['repeat']}: "
                      f"{'OK' if res.get('success') else 'FAIL'} {res.get('collisions') or res.get('error') or ''} "
                      f"({res.get('wall_sec')} s)", flush=True)

    slots = [(int(s.split(":")[0]), int(s.split(":")[1])) for s in args.slots.split(",")]
    threads = []
    for i, slot in enumerate(slots):
        t = threading.Thread(target=worker, args=(slot,), daemon=True)
        t.start()
        threads.append(t)
        time.sleep(20)                                  # stagger the CARLA starts
    for t in threads:
        t.join()
    summary(args.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
