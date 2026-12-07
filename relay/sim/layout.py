"""Where one episode's files live inside a CARLA evaluation run directory.

Two layouts exist. Readers go through :class:`Episode` and accept both.

v2 (``EPISODE_LAYOUT=v2`` + the ``carla.flat_episode_dir`` config; written by
runs from 2026-12-07 on and by ``tools/migrate_episode_layout.py``)::

    episodes/<name>/
      result.json                 leaderboard checkpoint (scores, infractions)
      result.sim_limit.json       criteria at the 180 s simulation cutoff, if it fired
      run_info.json               agent-side manifest
      vlm_summary.json            every System 2 call of the episode, chronological
      recovery_query_budget.json  System 2 queries spent (shared by all attempts)
      video/front_topdown.mp4
      trace/predictions.jsonl     20 Hz: selected source, plan, applied control
      trace/perception.jsonl      5 Hz: ego pose + detections
      trace/primitives.jsonl      Relay library plans (one row per plan)
      vlm/<task>/                 System 2 prompts, images and answers per task (recovery_select,
                                  semantic_takeover, stop_sign, stationary_vru_review, ...)
      logs/evaluator.log          evaluator stdout (game time, harness events)
      logs/evaluator_live.txt     leaderboard debug checkpoint
      logs/bridgedrive_worker.log perception worker stderr
      attempts/<k>/               an earlier, infrastructure-failed attempt (same tree)

legacy (runs up to 2026-12-04)::

    res/<id>_res.json, res/<id>_res.sim_limit.json
    slots/slot*/logs/<id>_shard0.log
    relay_trace/primitives.jsonl  (all episodes mixed, no episode column)
    episodes/<name>/scenarios/RouteScenario_<id>/
      predictions/NNNNN.json, perception_telemetry.jsonl, recordings/*.mp4,
      recovery_select/, semantic_takeover/, ... , run_info.json
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional


def episode_id(name: str) -> str:
    """``Base_CustomObstacles_0024`` -> ``0024``."""
    return name.rsplit("_", 1)[-1]


@dataclass(frozen=True)
class Episode:
    run: Path
    name: str

    # ------------------------------------------------------------------ layout
    @property
    def dir(self) -> Path:
        return Path(self.run) / "episodes" / self.name

    @property
    def id(self) -> str:
        return episode_id(self.name)

    @property
    def is_v2(self) -> bool:
        d = self.dir
        if (d / "result.json").exists() or (d / "trace").is_dir() or (d / "logs" / "evaluator.log").exists():
            return True
        return not (d / "scenarios").is_dir() and not (Path(self.run) / "res").is_dir()

    @property
    def scenario_dir(self) -> Path:
        """Directory the agent wrote into (v2: the episode dir itself)."""
        if self.is_v2:
            return self.dir
        dirs = sorted((self.dir / "scenarios").glob("RouteScenario_*"))
        if len(dirs) != 1:
            raise FileNotFoundError(f"expected one scenario under {self.dir}, got {dirs}")
        return dirs[0]

    # ------------------------------------------------------------------ files
    @property
    def result(self) -> Path:
        if self.is_v2:
            return self.dir / "result.json"
        return Path(self.run) / "res" / f"{self.id}_res.json"

    @property
    def sim_limit(self) -> Path:
        return self.result.with_suffix(".sim_limit.json")

    @property
    def evaluator_log(self) -> Optional[Path]:
        if self.is_v2:
            p = self.dir / "logs" / "evaluator.log"
            return p if p.exists() else None
        hits = sorted(glob.glob(str(Path(self.run) / "slots" / "slot*" / "logs" / f"{self.id}_shard0.log")),
                      key=os.path.getmtime)
        return Path(hits[-1]) if hits else None      # the scored attempt is the latest one

    @property
    def perception(self) -> Path:
        if self.is_v2:
            return self.dir / "trace" / "perception.jsonl"
        return self.scenario_dir / "perception_telemetry.jsonl"

    @property
    def primitives(self) -> Optional[Path]:
        """Relay library trace of this episode (legacy runs have only a run-wide mixed file)."""
        return self.dir / "trace" / "primitives.jsonl" if self.is_v2 else None

    @property
    def video(self) -> Optional[Path]:
        sub = "video" if self.is_v2 else "recordings"
        hits = sorted((self.scenario_dir / sub).glob("*.mp4"))
        return hits[0] if hits else None

    @property
    def vlm_dir(self) -> Path:
        return self.dir / "vlm" if self.is_v2 else self.scenario_dir

    # ------------------------------------------------------------------ data
    def predictions(self) -> Iterator[Dict]:
        """Per-frame planner records in frame order (20 Hz)."""
        if self.is_v2:
            path = self.dir / "trace" / "predictions.jsonl"
            if not path.exists():
                return iter(())
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            return iter(sorted(rows, key=lambda r: int(r["frame_index"])))
        files = sorted(glob.glob(str(self.scenario_dir / "predictions" / "*.json")))
        return (json.loads(Path(f).read_text()) for f in files)

    def prediction(self, frame: int) -> Dict:
        if not self.is_v2:
            return json.loads((self.scenario_dir / "predictions" / f"{int(frame):05d}.json").read_text())
        for row in self.predictions():
            if int(row["frame_index"]) == int(frame):
                return row
        raise KeyError(frame)


def episodes(run: Path) -> List[Episode]:
    """Requested episodes of a run (falls back to the episodes/ listing)."""
    run = Path(run)
    req = run / "episodes_requested.json"
    names = (json.loads(req.read_text())["episodes"] if req.exists()
             else sorted(p.name for p in (run / "episodes").iterdir() if p.is_dir()))
    return [Episode(run, n) for n in names]


def episode_by_id(run: Path, eid: str) -> Episode:
    hits = [e for e in episodes(run) if e.id == eid]
    if not hits:
        raise FileNotFoundError(f"no episode *_{eid} in {run}")
    return hits[0]
