"""Evidence helpers for one episode of a CARLA evaluation run (also a CLI for the diagnosing model).

    python -m relay.diagnose.evidence summary --run RUN --episode 0015
        result, System 2 decisions, a deduplicated timeline of key harness events (with log line
        numbers and sim time), a 1 s track of speed / control source / position, and, for every
        collision the leaderboard recorded, the sim time at which the ego was closest to it.
    python -m relay.diagnose.evidence frames --run RUN --episode 0015 --start 20 --end 45 --step 2 --out DIR
        a tiled image of the recorded video (front camera + BEV) between two sim times.

A run directory is what ``relay.sim.carla_runner`` / AgenticDriving's supervisor writes:
``res/<id>_res.json``, ``episodes/<name>/scenarios/<route>/...`` and ``slots/slot*/logs/<id>_shard0.log``.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

GAME_TIME = re.compile(r"Game time = ([0-9.]+)")
PID = re.compile(r"sparsedrivev2_pid src=(\S+) tgt=\S+ ego=([0-9.\-]+) m/s desired=([0-9.\-]+)")
PLAY = re.compile(r"commit-hold: playing '(\w+)' progress=(\d+)/(\d+)")
COORD = re.compile(r"x=(-?[0-9.]+), y=(-?[0-9.]+)")
KEY_INFO = ("temporal tree '", "commit-hold trial primitive", "route re-entry", "latched lane bypass",
            "lane bypass blocker cleared", "sensed static road closure", "commit-hold tabu", "menu_exhausted",
            "budget", "sim-limit", "emergency", "collid", "Collision")
NUM = re.compile(r"-?\d+(\.\d+)?")


# ----------------------------------------------------------------------------- locating files (both run layouts)
def _ep(run: Path, eid: str):
    from relay.sim.layout import episode_by_id

    return episode_by_id(Path(run), eid)


def episode_name(run: Path, eid: str) -> str:
    return _ep(run, eid).name


def scenario_dir(run: Path, eid: str) -> Path:
    return _ep(run, eid).scenario_dir


def log_path(run: Path, eid: str) -> Path:
    path = _ep(run, eid).evaluator_log          # the scored attempt
    if path is None:
        raise FileNotFoundError(f"no evaluator log for {eid}")
    return Path(path)


def video_path(run: Path, eid: str) -> Optional[Path]:
    return _ep(run, eid).video


def episode_ids(run: Path) -> List[str]:
    from relay.sim.layout import episodes

    return sorted(e.id for e in episodes(Path(run)) if e.result.exists())


# ----------------------------------------------------------------------------- result
def result(run: Path, eid: str) -> Dict[str, Any]:
    data = json.loads(_ep(run, eid).result.read_text())
    records = data.get("_checkpoint", {}).get("records") or [{}]
    rec = records[0]
    return {"episode": episode_name(run, eid), "status": rec.get("status"), "scores": rec.get("scores", {}),
            "infractions": {k: v for k, v in (rec.get("infractions") or {}).items() if v},
            "meta": rec.get("meta", {})}


def system2(run: Path, eid: str) -> List[Dict[str, Any]]:
    out = []
    for p in sorted(_ep(run, eid).vlm_dir.glob("**/recovery_reason.jsonl")):
        for line in open(p):
            d = json.loads(line)
            cand = d.get("candidates") or []
            first = cand[0] if isinstance(cand, list) and cand and isinstance(cand[0], dict) else {}
            out.append({"t": round(float(d.get("timestamp") or 0.0), 2), "kind": d.get("kind"),
                        "menu": d.get("action_names"), "pick": first.get("action"),
                        "args": {k: first.get(k) for k in ("target_speed_mps", "lateral_distance_m") if first.get(k) is not None},
                        "front_blockage": d.get("front_blockage"), "reasoning": d.get("reasoning"),
                        "error": d.get("error"), "latency_s": d.get("elapsed_sec")})
    return out


# ----------------------------------------------------------------------------- log timeline
def _template(msg: str) -> str:
    return NUM.sub("#", msg)[:90]


def scan_log(path: Path) -> Dict[str, Any]:
    """One pass over the episode log: key events (deduplicated), commits, a 1 s track."""
    t = 0.0
    events: List[Dict[str, Any]] = []
    last_tpl: Optional[str] = None
    commits: List[Dict[str, Any]] = []
    prev_play: Optional[Tuple[str, int]] = None
    track: "OrderedDict[int, Dict[str, Any]]" = OrderedDict()
    summary_lines: List[str] = []
    in_summary = False
    with open(path, errors="replace") as fh:
        for n, line in enumerate(fh, 1):
            m = GAME_TIME.search(line)
            if m:
                t = float(m.group(1))
                continue
            m = PID.search(line)
            if m:
                sec = int(t)
                if sec not in track:
                    track[sec] = {"t": sec, "speed": float(m.group(2)), "desired": float(m.group(3)), "src": m.group(1)}
                continue
            m = PLAY.search(line)
            if m:
                name, k = m.group(1), int(m.group(2))
                if prev_play is None or name != prev_play[0] or k < prev_play[1]:
                    commits.append({"t": round(t, 2), "primitive": name, "steps": int(m.group(3)), "line": n})
                prev_play = (name, k)
                continue
            if "┃" in line or "│" in line or "╒" in line or "Criterion" in line:
                if "Criterion" in line:
                    in_summary = True
                if in_summary:
                    summary_lines.append(re.sub(r"\x1b\[[0-9;]*m", "", line.rstrip()))
                continue
            is_warn = " WARNING " in line or " ERROR " in line
            if not (is_warn or any(k in line for k in KEY_INFO)):
                continue
            msg = line.split(": ", 1)[-1].strip() if "agenticdriving" in line else line.strip()
            tpl = _template(msg)
            if events and tpl == last_tpl:
                events[-1]["repeat"] += 1
                events[-1]["t_last"] = round(t, 2)
                continue
            events.append({"t": round(t, 2), "line": n, "level": "W" if is_warn else "I", "msg": msg[:400],
                           "repeat": 1, "t_last": round(t, 2)})
            last_tpl = tpl
    return {"events": events, "commits": commits, "track": list(track.values()), "leaderboard_table": summary_lines[-40:]}


def ego_track(run: Path, eid: str, every_s: float = 0.25) -> List[Tuple[float, float, float]]:
    path = _ep(run, eid).perception
    out: List[Tuple[float, float, float]] = []
    if not path.exists():
        return out
    last = -1e9
    with open(path) as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            ts, pos = d.get("sim_timestamp"), d.get("ego_pos")
            if ts is None or not pos or ts - last < every_s:
                continue
            out.append((float(ts), float(pos[0]), float(pos[1])))
            last = ts
    return out


def locate_infractions(res: Dict[str, Any], track: List[Tuple[float, float, float]]) -> List[Dict[str, Any]]:
    """For every infraction text carrying a position, the sim time the ego was closest to it."""
    out = []
    for kind, items in res["infractions"].items():
        for text in items:
            m = COORD.search(str(text))
            if not m or not track:
                continue
            x, y = float(m.group(1)), float(m.group(2))
            t, d = min(((ts, math.hypot(px - x, py - y)) for ts, px, py in track), key=lambda v: v[1])
            out.append({"kind": kind, "text": str(text)[:200], "closest_t": round(t, 2), "distance_m": round(d, 2)})
    return out


def summary(run: Path, eid: str) -> Dict[str, Any]:
    run = Path(run)
    res = result(run, eid)
    scan = scan_log(log_path(run, eid))
    track = ego_track(run, eid)
    pos_by_sec = {}
    for ts, x, y in track:
        pos_by_sec.setdefault(int(ts), (round(x, 1), round(y, 1)))
    rows, prev = [], None
    for r in scan["track"]:
        key = (r["src"], round(r["speed"], 0))
        if key != prev or r["t"] % 5 == 0:
            rows.append({**r, "pos": pos_by_sec.get(r["t"])})
        prev = key
    ep = _ep(run, eid)
    return {"result": res, "files": {"log": str(log_path(run, eid)), "episode_dir": str(ep.dir),
                                     "scenario_dir": str(ep.scenario_dir), "vlm_dir": str(ep.vlm_dir),
                                     "video": str(ep.video or "")},
            "infraction_times": locate_infractions(res, track),
            "system2": system2(run, eid), "commits": scan["commits"], "events": scan["events"],
            "track_1s": rows, "leaderboard_table": scan["leaderboard_table"]}


def render_summary(s: Dict[str, Any]) -> str:
    r = s["result"]
    out = [f"# {r['episode']}", f"status: {r['status']}", f"scores: {json.dumps(r['scores'])}",
           "infractions:"] + [f"  - {k}: {v}" for k, v in r["infractions"].items()]
    out += ["", "## files"] + [f"- {k}: {v}" for k, v in s["files"].items()]
    out += ["", "## recorded infractions located on the ego track (closest approach)"]
    out += [f"- {x['kind']} at sim {x['closest_t']} s (ego {x['distance_m']} m away): {x['text']}" for x in s["infraction_times"]] or ["- none"]
    out += ["", "## System 2 queries (sim s)"]
    for q in s["system2"]:
        out.append(f"- t={q['t']} pick={q['pick']} args={q['args']} menu={q['menu']} err={q['error']} latency={q['latency_s']}")
        out.append(f"    front: {str(q['front_blockage'])[:300]}")
        out.append(f"    why:   {str(q['reasoning'])[:300]}")
    out += ["", "## committed primitives (start sim s, log line)"]
    out += [f"- t={c['t']} {c['primitive']} ({c['steps']} rows) line {c['line']}" for c in s["commits"]] or ["- none"]
    out += ["", "## key harness events (deduplicated: first t / last t, repeats, log line)"]
    for e in s["events"]:
        rep = f" x{e['repeat']} until {e['t_last']}" if e["repeat"] > 1 else ""
        out.append(f"- [{e['level']}] t={e['t']}{rep} line {e['line']}: {e['msg']}")
    out += ["", "## 1 s track (rows where control source or rounded speed changes, plus every 5 s)",
            "t | speed m/s | desired | control source | ego x,y"]
    out += [f"{r['t']} | {r['speed']:.2f} | {r['desired']:.2f} | {r['src']} | {r['pos']}" for r in s["track_1s"]]
    out += ["", "## leaderboard criteria table"] + s["leaderboard_table"]
    return "\n".join(out)


# ----------------------------------------------------------------------------- frames
def speedup(run: Path, eid: str) -> float:
    with open(log_path(run, eid), errors="replace") as fh:
        for line in fh:
            m = re.search(r"speedup=([0-9.]+)x", line)
            if m:
                return float(m.group(1))
    return 4.0


def ffmpeg() -> str:
    for cand in (shutil.which("ffmpeg"), os.path.join(os.path.dirname(sys.executable), "ffmpeg")):
        if cand and os.path.exists(cand):
            return cand
    raise RuntimeError("ffmpeg not found")


def frames(run: Path, eid: str, start: float, end: float, step: float, out: Path, cols: int = 2,
           width: int = 740) -> Path:
    """Tile frames of the episode video between sim times ``start`` and ``end`` (every ``step`` s) into one PNG."""
    run, out = Path(run), Path(out)
    video = video_path(run, eid)
    if video is None:
        raise FileNotFoundError("no recording for this episode")
    k = speedup(run, eid)
    n = max(1, int(round((end - start) / step)) + 1)
    if n > 24:
        raise ValueError(f"{n} frames requested; at most 24 per image (raise step or narrow the window)")
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{eid}_{start:g}-{end:g}s_every{step:g}s"
    tmp = out / f".{tag}"
    tmp.mkdir(exist_ok=True)
    label = f"drawtext=text='sim %{{eif\\:(t+{start / k})*{k}\\:d}}s':x=8:y=8:fontsize=22:fontcolor=yellow:box=1:boxcolor=black"
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-ss", f"{start / k}", "-t", f"{(end - start) / k + 1e-3}", "-i", str(video),
                    "-vf", f"fps={k / step},scale={width}:-1,{label}", "-frames:v", str(n), str(tmp / "f_%02d.png")], check=True)
    got = len(list(tmp.glob("f_*.png")))
    rows = max(1, math.ceil(got / cols))
    target = out / f"{tag}.png"
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-i", str(tmp / "f_%02d.png"), "-vf", f"tile={cols}x{rows}", str(target)],
                   check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return target


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary")
    s.add_argument("--run", required=True)
    s.add_argument("--episode", required=True, help="4-digit id")
    s.add_argument("--json", action="store_true")
    s.add_argument("--out", default=None, help="write the summary to this file and print only its path and headline")
    f = sub.add_parser("frames")
    f.add_argument("--run", required=True)
    f.add_argument("--episode", required=True)
    f.add_argument("--start", type=float, required=True, help="sim seconds")
    f.add_argument("--end", type=float, required=True)
    f.add_argument("--step", type=float, default=2.0)
    f.add_argument("--cols", type=int, default=2)
    f.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "summary":
        s = summary(Path(args.run), args.episode)
        text = json.dumps(s, indent=1, default=str) if args.json else render_summary(s)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text + "\n")
            r = s["result"]
            print(f"wrote {args.out} ({text.count(chr(10)) + 1} lines); {r['episode']}: {r['status']} "
                  f"DS={r['scores'].get('score_composed')} RC={r['scores'].get('score_route')}; "
                  f"{len(s['system2'])} System 2 queries, {len(s['commits'])} commits, {len(s['events'])} key events")
        else:
            print(text)
    else:
        print(frames(Path(args.run), args.episode, args.start, args.end, args.step, Path(args.out), cols=args.cols))


if __name__ == "__main__":
    main()
