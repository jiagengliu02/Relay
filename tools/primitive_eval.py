#!/usr/bin/env python
"""Test one primitive on its own in CARLA, from the moment the source run started choosing one.

The world is replayed with the source run's own controls (old world) up to the step at which the
source run committed the recovery that ``handover_eval`` anchors on (the failed one, else the
first); there the stack takes over, but its orchestrator runs neither System 0 nor System 1: the
named primitive is committed at once and runs closed loop until it ends (exit or abort), unverified
and without the harness's NC/DAC guards (bridge ``RELAY_FORCE_PRIMITIVE``); then the car brakes in
place until the window ends, so what is judged is what the primitive did.

    python tools/primitive_eval.py --name prim_c28 --lib artifacts/runs/standoff/library/v0026 \
        --cases Base_CustomObstacles_0020:lane_bypass_left+back_bypass_left,Base_CustomObstacles_0025:lane_bypass_right \
        --repeats 2 --slots 0:30000,4:30500

Per run (artifacts/handover/<name>/results.jsonl): how the primitive ended (``end``: exit / abort /
not_applicable / timeout / none), its last reason and step sequence, collisions, and the strict
judgement (props passed and back in lane, tools/strict_success.judge).
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from relay.paths import ARTIFACTS                                            # noqa: E402
from relay.sim import prefix_replay as px                                    # noqa: E402
from handover_eval import LEAD, SOURCE_OVERRIDES, WARMUP, outcome, start_of  # noqa: E402
from strict_success import judge                                             # noqa: E402
from handover_eval import SOURCE                                             # noqa: E402

DEFAULT_ENV = {"RELAY_CLOSED_LOOP": "1", "RELAY_SIGNED_SPEED": "1",
               "RELAY_PERCEPTION_VELOCITY_CHECK": "1", "RELAY_PERCEPTION_SPEED_FROM_TRACK": "1",
               "RELAY_PERCEPTION_RADAR_FAR": "2", "RELAY_PERCEPTION_SPEED_DOWN": "1",
               "RELAY_PERCEPTION_NEAR_PROP_M": "4"}


def anchor_primitive(episode: str, step: int) -> str:
    """The primitive the source run committed at agent step ``step`` (prediction frame step - 1)."""
    index = ARTIFACTS / "sources" / f"carla_{SOURCE}" / "segments.jsonl"
    row = next(json.loads(l) for l in open(index) if json.loads(l)["episode"] == episode)
    seg = next(s for s in row["segments"] if int(s["commit_frame"]) + 1 == step)
    return str(seg["primitive"])


def primitive_end(run_dir: Path, name: str) -> Dict[str, object]:
    """How the forced primitive ended, from the run's relay trace."""
    path = Path(run_dir) / "relay_trace" / "primitives.jsonl"
    rows = [json.loads(l) for l in open(path)] if path.exists() else []
    start = next((r for r in rows if r.get("primitive") == name + "@forced_start"), None)
    end = next((r for r in rows if r.get("primitive") == name + "@forced_end"), None)
    events = {r.get("event") for r in rows if r.get("event")}
    last = next((r for r in reversed(rows) if str(r.get("primitive", "")).startswith(name + "@closed_loop")
                 or r.get("primitive") == name + "@forced_end"), start)
    steps = []
    for r in rows:
        if str(r.get("primitive", "")).startswith(name + "@"):
            for t in r.get("transitions") or []:
                if len(t) > 2 and (not steps or steps[-1] != t[2]):
                    steps.append(t[2])
    if start is None:
        kind = "none"
    elif "forced_not_applicable" in events or start.get("status") == "not_applicable" or not start.get("path"):
        kind = "declined_" + str(start.get("status"))           # the primitive planned no usable maneuver here
    elif "forced_timeout" in events:
        kind = "timeout"
    elif end is not None:
        kind = str(end.get("status"))
    else:
        kind = "running_at_end"
    return {"end": kind, "reason": (last or {}).get("reason"), "prim_steps": steps[:60],
            "t_start": (start or {}).get("timestamp"), "t_end": (end or {}).get("timestamp")}


def run_one(job: Dict[str, object], slot, name: str) -> Dict[str, object]:
    gpu, port = slot
    st = job["start"]
    prim = job["primitive"]
    controls = ARTIFACTS / "handover" / name / "controls" / f"{st['episode']}.jsonl"
    label = f"{name}/{st['episode']}_{prim}_r{job['repeat']}"
    (ARTIFACTS / "carla" / name).mkdir(parents=True, exist_ok=True)
    env = {"REPLAY_CONTROLS": str(controls), "HANDOVER_STEP": str(st["handover"]), "WARMUP_STEPS": str(WARMUP),
           "RELAY_FORCE_PRIMITIVE": prim, "RELAY_FORCE_AT_S": f"{st['handover'] * 0.05 + 0.01:.3f}",
           "RELAY_FORCE_MAX_S": str(job["max_s"]), "RELAY_FORCE_ARGS": json.dumps(job.get("args") or {}),
           **dict(job.get("env") or {})}
    cj = px.prepare(Path(job["library"]), st["episode"], label, gpu, port, port + 200, px.HANDOVER_AGENT, env,
                    st["sim_limit_sec"], old_world=True, overrides=SOURCE_OVERRIDES)
    t0 = time.time()
    rc = px.run(cj)
    row = {"episode": st["episode"], "primitive": prim, "repeat": job["repeat"], "library": job["library"],
           "run": str(cj.run_dir), "exit": rc, "wall_sec": round(time.time() - t0), "handover": st["handover"],
           **outcome(cj.run_dir)}
    row.update(primitive_end(cj.run_dir, prim))
    try:
        ok, why = judge(row)
    except Exception as exc:                           # noqa: BLE001
        ok, why = None, f"judge error: {exc!r}"
    row["strict"] = ok
    row["strict_why"] = why
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--lib", required=True, help="library directory")
    ap.add_argument("--cases", required=True,
                    help="EPISODE:prim1+prim2,... (ladder names, e.g. lane_bypass_left, back_left, wait)")
    ap.add_argument("--args", default="{}", help="JSON arguments for every primitive (defaults otherwise)")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--max-s", type=float, default=150.0, help="stop the primitive after this long")
    ap.add_argument("--tail-s", type=float, default=10.0, help="window after --max-s")
    ap.add_argument("--env", action="append", default=[], help="extra KEY=VALUE (replaces the defaults' key)")
    ap.add_argument("--no-default-env", action="store_true")
    ap.add_argument("--slots", required=True)
    args = ap.parse_args()

    out_dir = ARTIFACTS / "handover" / args.name
    (out_dir / "controls").mkdir(parents=True, exist_ok=True)
    env = {} if args.no_default_env else dict(DEFAULT_ENV)
    env.update(dict(kv.split("=", 1) for kv in args.env))
    jobs, starts = [], {}
    for case in [c for c in args.cases.split(",") if c]:
        ep, prims = case.split(":", 1)
        st = dict(start_of(ep))
        # the step the source run committed the recovery handover_eval anchors on
        st["handover"] = int(st["failed_recovery_step"] if st["anchor"] == "failed" else st["first_recovery_step"])
        st["window_end_step"] = st["handover"] + int((args.max_s + args.tail_s) * 20)
        st["sim_limit_sec"] = int(math.ceil(st["window_end_step"] * 0.05)) + 1
        starts[ep] = st
        path = out_dir / "controls" / f"{ep}.jsonl"
        if not path.exists():
            ctl = px.controls_from_episode(Path(st["scenario"]), Path(st["shard_log"]))
            path.write_text("".join(json.dumps({"control": c}) + "\n" for c in ctl))
        names = [p for p in prims.split("+") if p]
        names = [anchor_primitive(ep, st["handover"]) if p == "auto" else p for p in names]
        st["primitives"] = names
        for prim in names:
            for r in range(args.repeats):
                jobs.append({"start": st, "primitive": prim, "repeat": r, "library": str(Path(args.lib).resolve()),
                             "env": env, "args": json.loads(args.args), "max_s": args.max_s})
    (out_dir / "starts.json").write_text(json.dumps(starts, indent=1) + "\n")
    (out_dir / "eval.json").write_text(json.dumps(vars(args), indent=1, default=str) + "\n")
    results = out_dir / "results.jsonl"
    done = set()
    if results.exists():
        done = {(r["episode"], r["primitive"], r["repeat"]) for r in map(json.loads, open(results))}
    jobs = [j for j in jobs if (j["start"]["episode"], j["primitive"], j["repeat"]) not in done]
    jobs.sort(key=lambda j: (j["repeat"], j["start"]["episode"], j["primitive"]))
    print(f"{len(jobs)} runs to do; {len(done)} already done", flush=True)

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
                res = {"episode": job["start"]["episode"], "primitive": job["primitive"], "repeat": job["repeat"],
                       "error": repr(exc), "success": False}
            with lock:
                with open(results, "a") as f:
                    f.write(json.dumps(res, default=str) + "\n")
                print(f"[{time.strftime('%H:%M:%S')}] {res['episode']} {res['primitive']} r{res['repeat']}: "
                      f"end={res.get('end')} strict={res.get('strict')} {res.get('collisions') or res.get('error') or ''} "
                      f"({res.get('strict_why')}; {res.get('wall_sec')} s)", flush=True)

    slots = [(int(s.split(":")[0]), int(s.split(":")[1])) for s in args.slots.split(",")]
    threads = []
    for slot in slots:
        t = threading.Thread(target=worker, args=(slot,), daemon=True)
        t.start()
        threads.append(t)
        time.sleep(20)
    for t in threads:
        t.join()
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
