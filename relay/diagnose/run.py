"""Diagnose a whole CARLA evaluation: one investigation per episode, then one clustering call.

Output layout (``<run>/diagnosis/<tag>/`` by default)::

    manifest.json                 what produced this: eval, library, model, effort, CLI version, prompt hashes,
                                  Relay git state, episodes, timings, cost per call
    episodes/<id>.md              the report (scene, what happened, failure, what should have been done, evidence)
    episodes/<id>.json            structured events (schema in prompts/episode_task.md)
    episodes/<id>.transcript.jsonl  the full model transcript (stream-json)
    frames/<id>/*.png             the images the model looked at
    clusters.md / clusters.json   clusters over all events (+ cross-cutting findings, regression set)
    clusters.transcript.jsonl
    failures.jsonl                one line per failure event in the ledger's ``Failure`` form plus the diagnosis fields,
                                  the input of the next round's investigation
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from relay.diagnose import agent
from relay.diagnose.evidence import episode_ids, episode_name
from relay.paths import RELAY_ROOT

PROMPTS = Path(__file__).resolve().parent / "prompts"
EXAMPLE_EID = "0015"
EVENT_KEYS = ("id", "t_start", "type", "layer", "symptom", "should_do")
EPISODE_REQUIRED = ("episode", "events")
CLUSTERS_REQUIRED = ("clusters", "regression_set")


def _read(name: str) -> str:
    return (PROMPTS / name).read_text()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _git_state(path: Path) -> Dict[str, Any]:
    def git(*args):
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"), "dirty_files": len(git("status", "--porcelain").splitlines())}


@dataclass
class Config:
    model: str = "claude-opus-5-5"
    effort: str = "medium"
    library: str = "v0000"
    eval_id: str = "E0000"
    workers: int = 3
    timeout_s: float = 2400.0
    python: str = sys.executable


def validate_episode(data: Optional[Dict[str, Any]]) -> List[str]:
    if not isinstance(data, dict):
        return ["no JSON"]
    problems = [k for k in ("episode", "outcome", "events") if k not in data]
    for ev in data.get("events") or []:
        problems += [f"{ev.get('id', '?')}: missing {k}" for k in EVENT_KEYS if k not in ev]
    return problems


def episode_prompt(run: Path, eid: str, frames_dir: Path, cfg: Config) -> str:
    example = ""
    if eid != EXAMPLE_EID:
        example = ("Worked example of the expected depth (a different episode of an earlier evaluation; note how the "
                   "leaderboard said 'no collision' while the video showed a head-on standoff):\n\n"
                   + _read("example_0015.md"))
    return _read("episode_task.md").format(episode=episode_name(run, eid), eid=eid, eval_id=cfg.eval_id,
                                           library=cfg.library, run=run, frames_dir=frames_dir, python=cfg.python,
                                           example=example)


def diagnose_episode(run: Path, eid: str, out: Path, cfg: Config) -> Dict[str, Any]:
    frames_dir = out / "frames" / eid
    frames_dir.mkdir(parents=True, exist_ok=True)
    prompt = episode_prompt(run, eid, frames_dir, cfg)
    res = agent.run(prompt, system=_read("episode_system.md"), model=cfg.model, effort=cfg.effort, cwd=RELAY_ROOT,
                    transcript=out / "episodes" / f"{eid}.transcript.jsonl",
                    tools=("Read", "Grep", "Glob", "Bash"),
                    allowed=("Read", "Grep", "Glob", f"Bash({cfg.python} -m relay.diagnose.evidence *)"),
                    add_dirs=(run, frames_dir), timeout_s=cfg.timeout_s, required=EPISODE_REQUIRED)
    report = res.text.split("```json")[0].rstrip() if res.text else ""
    (out / "episodes" / f"{eid}.md").write_text(report + "\n")
    problems = validate_episode(res.data)
    if res.data is not None:
        (out / "episodes" / f"{eid}.json").write_text(json.dumps(res.data, indent=1) + "\n")
    return {"episode": eid, "ok": res.ok and not problems, "error": res.error, "schema_problems": problems,
            "cost_usd": res.cost_usd, "turns": res.turns, "elapsed_s": round(res.elapsed_s, 1),
            "usage": res.usage, "models": res.models}


def cluster(out: Path, eids: Sequence[str], cfg: Config, previous: Optional[Path] = None) -> Dict[str, Any]:
    parts = []
    for eid in eids:
        md, js = out / "episodes" / f"{eid}.md", out / "episodes" / f"{eid}.json"
        if js.exists():
            parts.append(f"## episode {eid}\n\n{md.read_text() if md.exists() else ''}\n\n```json\n{js.read_text()}\n```")
    prompt = (f"Evaluation {cfg.eval_id}, library {cfg.library}: {len(parts)} diagnosed episodes. "
              "Event ids are referenced as <4-digit episode id>/<event id>.\n\n")
    if previous and previous.exists():
        prompt += f"Previous clusters (reuse ids for the same mechanism):\n```json\n{previous.read_text()}\n```\n\n"
    prompt += "\n\n".join(parts)
    res = agent.run(prompt, system=_read("clusters_system.md"), model=cfg.model, effort=cfg.effort, cwd=RELAY_ROOT,
                    transcript=out / "clusters.transcript.jsonl", tools=(), timeout_s=cfg.timeout_s,
                    required=CLUSTERS_REQUIRED)
    (out / "clusters.md").write_text((res.text.split("```json")[0].rstrip() if res.text else "") + "\n")
    if res.data is not None:
        (out / "clusters.json").write_text(json.dumps(res.data, indent=1) + "\n")
    return {"ok": res.ok, "error": res.error, "cost_usd": res.cost_usd, "elapsed_s": round(res.elapsed_s, 1),
            "usage": res.usage, "models": res.models}


def failures(out: Path, eids: Sequence[str], cfg: Config) -> int:
    """Failure events in the ledger's ``Failure`` form (id, episode, source, primitive, symptom, frame) plus the rest."""
    clusters = {}
    cj = out / "clusters.json"
    if cj.exists():
        for c in json.loads(cj.read_text()).get("clusters", []):
            if not isinstance(c, dict):
                continue
            for m in c.get("members", []):
                clusters[m] = c.get("id")
    n = 0
    with open(out / "failures.jsonl", "w") as fh:
        for eid in eids:
            js = out / "episodes" / f"{eid}.json"
            if not js.exists():
                continue
            data = json.loads(js.read_text())
            for ev in data.get("events") or []:
                if ev.get("type") == "cost":
                    continue
                t = ev.get("commit_t") if ev.get("commit_t") is not None else ev.get("t_start")
                frame = int(round(float(t) * 20)) if t is not None else None
                key = f"{eid}/{ev['id']}"
                fh.write(json.dumps({"id": f"{cfg.eval_id}/{data['episode']}@{frame}#{ev['id']}",
                                     "episode": data["episode"], "source": cfg.eval_id,
                                     "primitive": ev.get("primitive") or "", "symptom": ev.get("symptom", ""),
                                     "frame": frame, "cluster": clusters.get(key), "event": ev}) + "\n")
                n += 1
    return n


def _final_text(transcript: Path) -> str:
    text = ""
    for line in open(transcript):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "result":
            text = str(event.get("result") or "")
    return text


def reparse(out: Path, cfg: Config = Config()) -> Dict[str, Any]:
    """Rebuild every output of a diagnosis from its saved transcripts (no model call)."""
    out = Path(out)
    manifest = json.loads((out / "manifest.json").read_text())
    done = []
    for tr in sorted((out / "episodes").glob("*.transcript.jsonl")):
        eid = tr.name.split(".")[0]
        text = _final_text(tr)
        (out / "episodes" / f"{eid}.md").write_text(text.split("```json")[0].rstrip() + "\n")
        data = agent.last_json_block(text, EPISODE_REQUIRED)
        if data is not None:
            (out / "episodes" / f"{eid}.json").write_text(json.dumps(data, indent=1) + "\n")
            done.append(eid)
        manifest["calls"].setdefault(eid, {})["schema_problems"] = validate_episode(data)
    ct = out / "clusters.transcript.jsonl"
    if ct.exists():
        text = _final_text(ct)
        (out / "clusters.md").write_text(text.split("```json")[0].rstrip() + "\n")
        data = agent.last_json_block(text, CLUSTERS_REQUIRED)
        if data is not None:
            (out / "clusters.json").write_text(json.dumps(data, indent=1) + "\n")
        manifest["calls"].setdefault("clusters", {})["ok"] = data is not None
    cfg = Config(**{**cfg.__dict__, "eval_id": manifest.get("eval_id", cfg.eval_id)})
    manifest["failures"] = failures(out, done, cfg)
    manifest["reparsed"] = datetime.now().isoformat(timespec="seconds")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def diagnose(run: Path, out: Optional[Path] = None, episodes: Optional[Sequence[str]] = None,
             cfg: Config = Config(), previous_clusters: Optional[Path] = None, log=print) -> Path:
    run = Path(run).resolve()
    tag = f"{cfg.eval_id}_{cfg.model}_{cfg.effort}_{datetime.now().strftime('%m%d_%H%M%S')}"
    out = Path(out or run / "diagnosis" / tag).resolve()
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    eids = list(episodes or episode_ids(run))
    manifest = {"eval_id": cfg.eval_id, "eval_run": str(run), "library": cfg.library, "episodes": eids,
                "model": cfg.model, "effort": cfg.effort, "claude_cli": agent.cli_version(),
                "prompts": {p.name: _sha(p.read_text()) for p in sorted(PROMPTS.glob("*.md"))},
                "relay_git": _git_state(RELAY_ROOT), "started": datetime.now().isoformat(timespec="seconds"),
                "calls": {}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    log(f"diagnosing {len(eids)} episodes of {run.name} -> {out}")
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=cfg.workers) as pool:
        futures = {pool.submit(diagnose_episode, run, eid, out, cfg): eid for eid in eids}
        for fut in cf.as_completed(futures):
            eid = futures[fut]
            try:
                rec = fut.result()
            except Exception as exc:                          # noqa: BLE001
                rec = {"episode": eid, "ok": False, "error": repr(exc)}
            manifest["calls"][eid] = rec
            (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
            log(f"[{eid}] ok={rec['ok']} {rec.get('error') or ''} {rec.get('schema_problems') or ''} "
                f"cost={rec.get('cost_usd')} {rec.get('elapsed_s')}s")
    done = [e for e in eids if (out / "episodes" / f"{e}.json").exists()]
    manifest["calls"]["clusters"] = cluster(out, done, cfg, previous_clusters)
    manifest["failures"] = failures(out, done, cfg)
    manifest["finished"] = datetime.now().isoformat(timespec="seconds")
    manifest["elapsed_s"] = round(time.time() - t0, 1)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    log(f"clusters ok={manifest['calls']['clusters']['ok']}; {manifest['failures']} failure events; {out}")
    return out
