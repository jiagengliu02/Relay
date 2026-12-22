"""Data for the step 1-4 review page: what each of the first four repair steps used and found.

Reads the source run index, the hand-over baseline (arm A of ``--name``), its agent logs, and the
stuck / collision localization files, and writes ``artifacts/review/<name>/data.json`` plus one
front-camera picture per located frame (``img/``).  Every number on the page comes from here.

    python tools/build_review.py --name custobs_r2
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relay.paths import ARTIFACTS                                              # noqa: E402

SOURCE = "v0000_full200_opus55med_1204_231732"
GAME = re.compile(r"Game time = ([0-9.]+)")
EVENTS = [  # (kind, pattern) -- the decision-relevant lines of an agent log
    ("stuck_trigger", re.compile(r"ego stayed within [0-9.]+m for [0-9.]+s; forcing recovery")),
    ("gen_failed", re.compile(r"commit-hold: primitive generation failed")),
    ("no_traj", re.compile(r"primitive recovery candidate '([a-z_]+)' produced no trajectory")),
    ("trial", re.compile(r"commit-hold trial primitive '([a-z_]+)': verifier ([0-9.]+) \((pass|fail)\)")),
    ("escalation", re.compile(r"VLM menu escalation for (.*?): exposing")),
    ("tree", re.compile(r"temporal tree '([a-z_]+)': selected=([0-9.]+) peak=[0-9.]+ robust=[0-9.]+ feasible=(\d+/\d+)")),
    ("vlm_declined", re.compile(r"recovery VLM declined every supplied primitive")),
    ("budget", re.compile(r"Recovery VLM query budget exhausted")),
    ("unavailable", re.compile(r"structured recovery unavailable \(([a-z_]+)\)")),
    ("commit", re.compile(r"committing primitive '([a-z_]+)'")),
    ("nc_trip", re.compile(r"NC gate tripped mid-hold on '([a-z_]+)'")),
    ("complete", re.compile(r"commit-hold: '([a-z_]+)' complete \[([^\]]+)\]")),
    ("error", re.compile(r"\bERROR\b (.*)")),
]


def parse_log(path: Path):
    """Decision-relevant events of one agent log, each with its frame (game time x 20 - 1)."""
    out, t = [], None
    with open(path, errors="replace") as fh:
        for line in fh:
            m = GAME.search(line)
            if m:
                t = float(m.group(1))
                continue
            if t is None:
                continue
            for kind, pat in EVENTS:
                m = pat.search(line)
                if m:
                    if kind == "error" and "primitive generation failed" in line:
                        break
                    out.append({"f": int(round(t * 20)) - 1, "k": kind, "g": list(m.groups())})
                    break
    return out


def decisions(events, handover):
    """One row per recovery decision after the hand-over: how it ended."""
    out, cur = [], None
    for e in events:
        if e["f"] < handover - 1:
            continue
        if cur is None or e["f"] != cur["f"]:
            cur = {"f": e["f"], "end": None, "lb": None}
            out.append(cur)
        k = e["k"]
        if k == "gen_failed":
            cur["end"] = "gen_failed"
        elif k == "commit" and cur["end"] is None:
            cur["end"] = "commit:" + e["g"][0]
        elif k == "unavailable":
            cur["end"] = "unavailable:" + e["g"][0]
        if k == "no_traj" and e["g"][0] == "lane_bypass_left":
            cur["lb"] = "no_traj"
        if k == "trial" and e["g"][0] == "lane_bypass_left":
            cur["lb"] = e["g"][2]
    return [d for d in out if d["end"]]


def scenario_dir(run: Path) -> Path:
    return next((run / "episodes").glob("*/scenarios/RouteScenario_*"))


def repro(run: Path):
    with open(scenario_dir(run) / "repro_log.jsonl") as fh:
        return {int(r["step"]): r for r in (json.loads(l) for l in fh)}


def sketch(rec, flags=()):
    """Ground-truth actors around the ego in the ego frame (x right, y forward), for a top-down drawing."""
    ego = next(a for a in rec["actors"] if a[0] == rec["ego_id"])
    x0, y0, yaw = ego[2], ego[3], math.radians(ego[6])
    c, s = math.cos(yaw), math.sin(yaw)
    out = []
    for a in rec["actors"]:
        dx, dy = a[2] - x0, a[3] - y0
        fwd, right = dx * c + dy * s, -dx * s + dy * c
        if abs(fwd) > 45 or abs(right) > 20:
            continue
        vf, vr = a[8] * c + a[9] * s, -a[8] * s + a[9] * c
        kind = "ego" if a[0] == rec["ego_id"] else ("vehicle" if a[1].startswith("vehicle") else
                                                    "walker" if a[1].startswith("walker") else "prop")
        out.append([kind, round(right, 2), round(fwd, 2), round(math.degrees(math.radians(a[6]) - yaw) % 360, 1),
                    round(vr, 2), round(vf, 2), str(a[0]) in flags, a[1].split(".")[-1], str(a[0])])
    return out


def picture(run: Path, frame: int, dest: Path):
    """The front-camera picture of the recovery query nearest ``frame`` (within 2 s), resized."""
    from PIL import Image

    sel = scenario_dir(run) / "recovery_select"
    best = None
    for p in sel.glob("frame_*_attempt_*_CAM_FRONT.jpg"):
        f = int(p.name.split("_")[1])
        if abs(f - frame) <= 40 and (best is None or abs(f - frame) < abs(best[0] - frame)):
            best = (f, p)
    if best is None:
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(best[1]).convert("RGB")
    im.thumbnail((640, 640))
    im.save(dest, quality=72)
    return {"file": f"img/{dest.name}", "frame": best[0]}


def window(events, f0, f1):
    return [e for e in events if f0 <= e["f"] <= f1 and e["k"] != "stuck_trigger"]


def attribute(row, win):
    """First broken link of the decision chain at a located stuck frame."""
    if any(e["k"] == "gen_failed" for e in win):
        return "harness_error"
    if row.get("cause") == "perception_phantom_mover":
        return "perception"
    if row.get("cause") == "perceived_traffic":
        return "unclear"                     # real traffic perceived in a gap the ground truth leaves open
    if row.get("lb") in ("no_trajectory", "not_offered"):
        return "library"
    if row.get("lb") == "verifier_fail":
        return "verifier"
    if row.get("vlm_declined_all") or (row.get("committed") or "").startswith(("brake", "wait", "creep")):
        return "vlm"
    return "execution"


FFMPEG = "/home/jiageng/bin/ffmpeg"


def clip(run: Path, frame: int, dest: Path, before: int, after: int):
    """A real-time, 5 fps cut of the run's own front + top-down recording around ``frame``.

    The recording keeps every 4th agent frame from the first prediction on and plays at 20 fps,
    so video time = (frame - first prediction) / 80 s.
    """
    import subprocess

    scen = scenario_dir(run)
    video = scen / "recordings" / "front_topdown.mp4"
    preds = sorted(int(p.stem) for p in (scen / "predictions").glob("*.json"))
    if not video.exists() or not preds:
        return None
    first = preds[0]
    t0 = max(0.0, (frame - before - first) / 80.0)
    mark = (frame - first) / 80.0 * 4 - t0 * 4
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{t0:.3f}", "-i", str(video),
           "-vf", "setpts=4*PTS,fps=5,scale=832:-2", "-t", f"{(before + after) / 20.0:.2f}",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "30", "-an", "-movflags", "+faststart", str(dest)]
    if not (dest.exists() and dest.stat().st_size >= 1000) and subprocess.run(cmd).returncode != 0:
        return None
    if not dest.exists() or dest.stat().st_size < 1000:
        return None
    return {"file": f"clips/{dest.name}", "mark_s": round(mark, 1), "from_frame": int(first + t0 * 80)}


def add_clips(out_dir: Path, runs_root: Path):
    """Cut one clip per located stuck frame (6 s before, 4 s after) and per collision (8 s / 2 s)."""
    from concurrent.futures import ThreadPoolExecutor

    data = json.loads((out_dir / "data.json").read_text())
    jobs = []
    for l in data["located"]:
        jobs.append((l, runs_root / l["run"], l["frame"], out_dir / "clips" / f"{l['run']}_{l['frame']}.mp4", 120, 80))
    for c in data["collisions"]:
        if c.get("contact_frame") is not None:
            jobs.append((c, runs_root / c["run"], c["contact_frame"],
                         out_dir / "clips" / f"{c['run']}_c{c['contact_frame']}.mp4", 160, 40))
    with ThreadPoolExecutor(16) as pool:
        for item, res in zip([j[0] for j in jobs], pool.map(lambda j: clip(*j[1:]), jobs)):
            item["clip"] = res
    (out_dir / "data.json").write_text(json.dumps(data, default=str))
    print(sum(1 for j in jobs if j[0].get("clip")), "of", len(jobs), "clips")


CONTROL = re.compile(r"sparsedrivev2_pid src=(\S+) .*?ego=([0-9.]+)")


def controllers(log: Path):
    """(frame, controller, ego speed) for every control tick of an agent log."""
    out, t = [], None
    with open(log, errors="replace") as fh:
        for line in fh:
            m = GAME.search(line)
            if m:
                t = int(round(float(m.group(1)) * 20)) - 1
                continue
            m = CONTROL.search(line)
            if m and t is not None:
                out.append((t, m.group(1), float(m.group(2))))
    return out


def stopped_in_path(scene):
    """Ground-truth vehicles standing (< 1 m/s) in the ego's own path (centres < 2.2 m apart sideways: the two bodies touch or overlap), up to 25 m ahead."""
    return [{"id": s[8], "right_m": s[1], "ahead_m": s[2], "model": s[7]} for s in scene or []
            if s[0] == "vehicle" and math.hypot(s[4], s[5]) < 1.0 and abs(s[1]) < 2.2 and 0 < s[2] < 25]


def add_standoff(out_dir: Path, runs_root: Path):
    """For each stuck run with located frames: the car standing in front of the ego, when it came
    within 40 m and when it stopped, what drove the ego meanwhile, and a clip of that moment."""
    data = json.loads((out_dir / "data.json").read_text())
    runs = {r["run"]: r for r in data["runs"]}
    for l in data["located"]:
        l["stopped_in_path"] = stopped_in_path(l.get("scene"))
    out = []
    for name in sorted({l["run"] for l in data["located"]}):
        frames = sorted((l for l in data["located"] if l["run"] == name), key=lambda l: l["frame"])
        car = next((l["stopped_in_path"][0] for l in frames if l["stopped_in_path"]), None)
        row = {"run": name, "handover": runs[name]["handover"], "first_located": frames[0]["frame"],
               "n_located": len(frames), "n_with_car": sum(1 for l in frames if l["stopped_in_path"]), "car": car}
        if car:
            run = runs_root / name
            close = stop = None
            track = []
            for step, rec in sorted(repro(run).items()):
                a = next((a for a in rec["actors"] if str(a[0]) == car["id"]), None)
                e = next(a for a in rec["actors"] if a[0] == rec["ego_id"])
                if a is None:
                    continue
                dist, sp, esp = math.dist(a[2:4], e[2:4]), math.hypot(a[8], a[9]), math.hypot(e[8], e[9])
                if step % 20 == 0:
                    track.append([step, round(sp, 1), round(dist, 1), round(esp, 1)])
                if close is None and dist < 40:
                    close = {"step": step, "car_mps": round(sp, 1), "ego_mps": round(esp, 1)}
                if stop is None and close and sp < 0.5:
                    stop = step
            row.update({"close": close, "stopped_at": stop,
                        "track": [x for x in track if close and close["step"] - 120 <= x[0] <= (stop or close["step"]) + 120]})
            if close:
                lo, hi = close["step"] - 60, close["step"] + 50
                ctl = collections.Counter(c[1].split(":")[0] for c in controllers(next((run / "logs").glob("*_shard0.log")))
                                          if lo <= c[0] <= hi and c[2] > 1.0)
                row["moving_ticks"] = dict(ctl)
                row["decisions"] = [x for x in runs[name]["timeline"] if lo <= x[0] <= hi]
                row["clip"] = clip(run, close["step"], out_dir / "clips" / f"{name}_onset{close['step']}.mp4",
                                   100, max(60, (stop or close["step"]) - close["step"] + 60))
        out.append(row)
    data["standoff"] = out
    (out_dir / "data.json").write_text(json.dumps(data, default=str))
    print(len(out), "standoff rows,", sum(1 for r in out if r.get("car")), "with a standing car")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="custobs_r2")
    ap.add_argument("--clips-only", action="store_true", help="only (re)cut the clips into an existing data.json")
    args = ap.parse_args()
    if args.clips_only:
        add_clips(ARTIFACTS / "review" / args.name, ARTIFACTS / "carla" / args.name)
        add_standoff(ARTIFACTS / "review" / args.name, ARTIFACTS / "carla" / args.name)
        return
    hand = ARTIFACTS / "handover" / args.name
    out_dir = ARTIFACTS / "review" / args.name
    (out_dir / "img").mkdir(parents=True, exist_ok=True)

    # ---- step 2/3 source: the full run the iteration starts from
    src = [json.loads(l) for l in open(ARTIFACTS / "sources" / f"carla_{SOURCE}" / "segments.jsonl")]
    source = [{"episode": r["episode"], "split": r["split"], "type": r["scenario_type"], "category": r["category"],
               "success": bool(r["success"]), "status": r["status"], "segments": len(r.get("segments") or []),
               "primitives": r.get("primitives_used")} for r in src]

    # ---- step 1: the hand-over baseline (arm A)
    rows = [json.loads(l) for l in open(hand / "results.jsonl")]
    rows = [r for r in rows if r["arm"] == "A"]
    raw = []
    for name in ("results_24slot_raw.jsonl", "results_pass2_raw.jsonl"):
        p = hand / name
        if p.exists():
            raw += [dict(json.loads(l), _pass=name) for l in open(p)]
    runs, logs = [], {}
    for r in rows:
        run = Path(r["run"])
        log = next((run / "logs").glob("*_shard0.log"), None)
        ev = parse_log(log) if log else []
        logs[run.name] = ev
        dec = decisions(ev, int(r["handover"]))
        errs = collections.Counter(e["g"][0][:120] for e in ev if e["k"] == "error")
        kind = "ok" if r["success"] else ("collision" if r["collisions"] else "stuck")
        runs.append({"run": run.name, "episode": r["episode"], "group": r["group"], "repeat": r["repeat"],
                     "result": kind, "collisions": r["collisions"], "status": r["status"],
                     "moved_last_10s_m": r.get("moved_last_10s_m"), "handover": r["handover"], "steps": r["steps"],
                     "decisions": len(dec), "gen_failed": sum(d["end"] == "gen_failed" for d in dec),
                     "errors": sum(errs.values()), "error_kinds": errs.most_common(4),
                     "ends": collections.Counter(d["end"] for d in dec).most_common(),
                     "timeline": [[d["f"], d["end"], d["lb"]] for d in dec]})
    retried = collections.Counter((r["episode"], r["repeat"]) for r in raw if r.get("status") in (None, "no result")
                                  or "no result" in str(r.get("status")))

    # ---- step 4: located stuck frames
    stuck = [json.loads(l) for l in open(hand / "stuck_frames.jsonl")]
    gt_cache = {}
    located = []
    run_dir = {Path(r["run"]).name: Path(r["run"]) for r in rows}
    for r in stuck:
        if "cause" not in r:
            continue
        run = run_dir[r["run"]]
        ev = logs.get(r["run"], [])
        win = window(ev, r["frame"] - 2, r["frame"] + 30)
        if r["run"] not in gt_cache:
            gt_cache = {r["run"]: repro(run)}
        rec = gt_cache[r["run"]].get(r["frame"] + 1)
        flags = {m.get("gt_id") for m in r.get("phantom_movers") or []}
        pic = picture(run, r["frame"], out_dir / "img" / f"{r['run']}_{r['frame']}.jpg")
        located.append({**{k: r[k] for k in r if k != "blocker_ids"}, "n_blockers": len(r["blocker_ids"]),
                        "attribution": attribute(r, win), "events": win, "picture": pic,
                        "scene": sketch(rec, flags) if rec else None})
    sampled = collections.Counter(r["run"] for r in stuck)

    # ---- step 4: located collisions
    collisions = []
    for name, group in (("collision_frames.jsonl", "target"), ("collision_frames_A_gen.jsonl", "general")):
        p = hand / name
        if not p.exists():
            continue
        for r in (json.loads(l) for l in open(p)):
            run = run_dir.get(r["run"])
            if run is None:
                continue
            ev = logs.get(r["run"], [])
            cf = r.get("contact_frame")
            item = {**r, "group": group}
            if cf is not None:
                item["events"] = window(ev, cf - 120, cf + 2)
                g = repro(run)
                rec = g.get(cf + 1) or g.get(cf)
                item["scene"] = sketch(rec, {str(r.get("other_id"))}) if rec else None
                item["picture"] = picture(run, r.get("maneuver_frame") or cf,
                                          out_dir / "img" / f"{r['run']}_c{cf}.jpg")
            collisions.append(item)

    data = {"name": args.name, "source_run": SOURCE, "source": source, "runs": runs,
            "no_result_retries": [[e, k, n] for (e, k), n in retried.items()],
            "stuck_sampled": sampled, "located": located, "collisions": collisions}
    (out_dir / "data.json").write_text(json.dumps(data, default=str))
    add_clips(out_dir, ARTIFACTS / "carla" / args.name)
    add_standoff(out_dir, ARTIFACTS / "carla" / args.name)
    print(out_dir / "data.json", len(runs), "runs", len(located), "located", len(collisions), "collisions")


if __name__ == "__main__":
    main()
