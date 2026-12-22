"""Proxy check of candidate libraries at the standoff moments of hand-over runs.

For every failed standoff that ``locate_standoff.py`` found in ``--name`` (arm A), three
frames: the onset (the ego sticks out, the oncoming car within 40 m and coming), the
stalemate start (1 s after that car stood) and deep in the stalemate (5 s later).  At each
frame, for every library given and for ``lane_bypass(side=left)`` and ``wait``:

* the scene the library gets: what the vehicle perceived at that frame (logged world,
  ``perceived(0)``); with the library's ``scene.json`` ``stationary_vehicles`` option the
  vehicles perceived within the option's radius of a vehicle perceived 1 s and 2 s earlier
  get zero velocity, as the bridge does on the vehicle;
* the onboard verifier's choice on the argument grid, judged on the *unfiltered* perceived
  scene (the verifier is not changed); with ``--perception-fix`` perception's own velocity check
  (``RELAY_PERCEPTION_VELOCITY_CHECK=1``) is emulated first, so verifier and library both see the
  standing cars standing;
* for the chosen profile (or the default one when none passes): the plan's steps, and how
  much of the body it takes out of the left lane (``gain_m``; ``out_end_m`` is how far it
  still sticks out at the end).

    python tools/proxy_standoff.py --name custobs_r2 --libraries artifacts/runs/standoff/library/v0002,...
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from relay.paths import ARTIFACTS                       # noqa: E402

HALF_W = 1.0
# RELAY_PERCEPTION_VELOCITY_CHECK=1 (AgenticDriving perception_helper): a vehicle whose displacement
# over 1 s says it stands still (< 0.6 m/s) gets zero velocity; emulated on logged perception
PERCEPTION_FIX = {"radius_m": 1.2, "max_mps": 1.0}


def _world_xy(o, pose):
    x0, y0, yaw = pose
    right = np.array([-math.sin(yaw), math.cos(yaw)])
    fwd = np.array([math.cos(yaw), math.sin(yaw)])
    return np.array([x0, y0]) + o.x * right + o.y * fwd


def filtered(scene, case, opt):
    """The bridge's stationary-vehicle option, on logged perception 1 s and 2 s before the frame."""
    from relay.sim import scenes
    from relay.sim.cases import Case, run_of
    from relay.sim.runner import _world

    dets = scenes.telemetry(case.episode, run_of(case.source))
    pose = scenes._record_at(dets, case.frame).pose
    radius, max_mps = float(opt.get("radius_m", 1.0)), float(opt.get("max_mps", 0.6))
    past = []
    for back in (20, 40):
        c = Case(case.episode, case.frame - back, case.primitive, case.values, case.source)
        try:
            sc = _world(c).perceived(0.0)
        except Exception:
            continue
        p = scenes._record_at(dets, case.frame - back).pose
        past.append((back / 20.0, [_world_xy(o, p) for o in sc.objects if o.kind == "vehicle"]))
    out = []
    for o in scene.objects:
        if o.kind == "vehicle":
            w = _world_xy(o, pose)
            if any(pts and min(float(np.hypot(*(q - w))) for q in pts) <= min(radius, max_mps * dt) for dt, pts in past):
                o = replace(o, vx=0.0, vy=0.0)
        out.append(o)
    return replace(scene, objects=tuple(out))


def one(job):
    episode, frame, source, what, libs, fix, prims = job
    from relay.library.execute import unroll
    from relay.library.store import load_library
    from relay.sim import verifier as V
    from relay.sim.cases import Case
    from relay.sim.runner import _frame, _world, start_state

    rows = []
    for libdir in libs:
        lib = load_library(Path(libdir))
        for prim, values in prims:
            case = Case(episode, frame, prim, values, source)
            try:
                world = _world(case)
                fr, probe = _frame(case)
                start, speed = start_state(case, 0, "default", world.base.ego.speed_mps)
                raw = world.perceived(0.0)
                if fix:      # perception's own velocity check on: the verifier sees the standing cars too
                    raw = filtered(raw, case, PERCEPTION_FIX)
                ctx = V.context(raw, fr, probe, start=start, speed=speed)
                seen = raw
                if lib.scene.get("stationary_vehicles"):
                    seen = filtered(raw, case, lib.scene["stationary_vehicles"])
                scene = seen.reframe(*start, speed_mps=speed)
                ranges = dict(lib.range_of(prim))
                choice = V.choose(lib[prim], scene, values, ranges, ctx)
                args = choice.args
                plan = unroll(lib[prim], scene, {**values, **(args or {})}, ranges=ranges)
                route = scene.route_lane
                left = scene.left
                sgn = 1.0
                if left is not None:
                    _s, dl = route.center.project(np.asarray(left.center.points)[len(left.center.points) // 2])
                    sgn = 1.0 if dl > 0 else -1.0
                half = 0.5 * route.width_m
                d0 = sgn * float(route.center.project(np.zeros(2))[1]) + HALF_W - half
                if plan.ok and plan.samples:
                    s = plan.samples[-1]
                    d1 = sgn * float(route.center.project(np.array([s.x, s.y]))[1]) + HALF_W - half
                else:
                    d1 = d0
                moving_ahead = [round(math.hypot(o.vx, o.vy), 1) for o in seen.objects
                                if o.kind == "vehicle" and 0 < o.y < 25 and abs(o.x) < 4.5]
                rows.append({"episode": episode, "frame": frame, "what": what, "library": Path(libdir).name,
                             "primitive": prim, "eligible": args is not None, "feasible": choice.feasible,
                             "plan_ok": bool(plan.ok and plan.samples), "path": plan.path() if plan.ok else plan.reason,
                             "out_start_m": round(d0, 2), "out_end_m": round(d1, 2), "gain_m": round(d0 - d1, 2),
                             "speeds_ahead": moving_ahead})
            except Exception as exc:
                rows.append({"episode": episode, "frame": frame, "what": what, "library": Path(libdir).name,
                             "primitive": prim, "error": f"{type(exc).__name__}: {exc}"})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--libraries", required=True, help="comma-separated library dirs")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", default="proxy_standoff.jsonl")
    ap.add_argument("--prims", default="lane_bypass:left,wait",
                    help="primitives to try, comma-separated, each optionally :side")
    ap.add_argument("--perception-fix", action="store_true",
                    help="emulate RELAY_PERCEPTION_VELOCITY_CHECK=1 (the verifier sees standing cars standing)")
    args = ap.parse_args()
    from relay.sim.cases import CARLA_PREFIX

    libs = [str(Path(p).resolve()) for p in args.libraries.split(",") if p]
    prims = tuple((s.split(":")[0], {"side": s.split(":")[1]} if ":" in s else {})
                  for s in args.prims.split(",") if s)
    jobs = []
    for r in map(json.loads, open(ARTIFACTS / "handover" / args.name / "standoff.jsonl")):
        so = r.get("standoff")
        if not so or not str(r.get("mechanism", "")).startswith("standoff"):
            continue
        src = f"{CARLA_PREFIX}{args.name}/{r['run']}"
        frames = [("onset", so["onset"])]
        if so.get("car_stopped"):
            frames += [("stalemate", so["car_stopped"] + 20), ("deep", so["car_stopped"] + 120)]
        for what, f in frames:
            jobs.append((r["episode"], int(f), src, what, libs, args.perception_fix, prims))
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for res in ex.map(one, jobs):
            rows.extend(res)
    out = ARTIFACTS / "handover" / args.name / args.out
    with open(out, "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"{len(jobs)} frames; errors {sum(1 for r in rows if 'error' in r)}")
    for prim in [q for q, _ in prims]:
        print(f"\n{prim}: eligible / gives back >=0.3 m / ends inside own lane  (by frame kind)")
        for lib in [Path(l).name for l in libs]:
            line = [lib]
            for what in ("onset", "stalemate", "deep"):
                rs = [r for r in rows if r.get("library") == lib and r.get("primitive") == prim
                      and r.get("what") == what and "error" not in r]
                el = sum(r["eligible"] for r in rs)
                gb = sum(r["eligible"] and r["gain_m"] >= 0.3 for r in rs)
                inside = sum(r["eligible"] and r["out_end_m"] <= 0.0 for r in rs)
                line.append(f"{what} {el}/{gb}/{inside} of {len(rs)}")
            print("  " + " | ".join(line))


if __name__ == "__main__":
    main()
