"""Rehearsal in CARLA: (routes, seeds, library version) -> route-level results.

The proxy decides which candidates are worth a simulator run; this runner is
where a candidate is confirmed with the frozen Systems 0, 1 and 2 in the loop
and with traffic that reacts.  It drives the existing evaluation stack of
AgenticDriving and does not replace any of it:

* the library reaches the harness through the overlay of
  :mod:`relay.library.bridge` (``PYTHONPATH`` + ``RELAY_LIBRARY``);
* routes are launched with AgenticDriving's own supervisor
  (``scripts/supervise_claude_eval.py``), the one that produced E_0, on a run
  directory prepared here from the E_0 config;
* results are read back from the run directory with the E_0 indexer.

``prepare`` writes the run directory and returns the command and environment;
``launch`` starts it.  Launching needs GPUs, CARLA and a model key in the
environment (``ANTHROPIC_API_KEY``); none of this is done implicitly, and
nothing in this module has been run against a live simulator yet.

A CARLA run evaluates whole routes, so its results are route-level: success is
the route's success bit, c_1 is recovery triggers per kilometre and c_2 the
recovery time of the route.

``confirm`` applies the install rule to two finished runs of the same routes
(the installed version and its candidate successor).  The reference run must
itself go through the bridge: the 0923 results were produced by the harness's
own primitives, not by library v0000, so they are not the "before" side.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from relay.library import bridge
from relay.paths import AGENTICDRIVING_ROOT, ARTIFACTS, E0_CONFIG, RELAY_ROOT
from relay.rehearsal.gate import Thresholds, Verdict, judge
from relay.rehearsal.paired import Paired, Side
from relay.sim.runner import Result
from relay.structure.candidate import Candidate

SUPERVISOR = "scripts/supervise_claude_eval.py"


@dataclass
class CarlaJob:
    run_dir: Path
    command: List[str]
    env: Dict[str, str]                      # variables added to the environment (no secrets are stored)
    episodes: List[str]
    library: str


@dataclass
class CarlaRunner:
    gpus: Sequence[int] = (0,)
    base_port: int = 29200
    tm_base: int = 29400
    simulation_time_limit_sec: int = 180
    traffic_seed: Optional[int] = None       # written into the run config when the harness exposes one
    root: Path = field(default_factory=lambda: ARTIFACTS / "carla")
    agenticdriving: Path = AGENTICDRIVING_ROOT
    python: str = sys.executable
    instances_per_gpu: int = 1
    # Overrides of ``agenticdriving.recovery_selector`` (System 2), e.g.
    # {"backend": "claude_cli", "model_id": "claude-opus-5-5", "claude_effort": "medium"}.
    # Empty: System 2 exactly as in the E_0 config.
    system2: Dict[str, Any] = field(default_factory=dict)
    # Any other config value, by dotted path from the top, e.g. {"agenticdriving.stop_sign.timeout_sec": 30}.
    # Only existing keys can be set.
    overrides: Dict[str, Any] = field(default_factory=dict)
    # Reproducible runs: block the simulator tick on the stop-sign / semantic-takeover /
    # perception VLM checks (an answer takes effect at a fixed simulation time), keep
    # every lidar return (no random dropoff) and read the speedometer at the tick.
    reproducible: bool = True

    def _write_config(self, path: Path) -> None:
        if not self.system2 and not self.overrides and not self.reproducible:
            shutil.copy2(E0_CONFIG, path)
            return
        import yaml

        config = yaml.safe_load(E0_CONFIG.read_text())
        if self.reproducible:
            harness = config["agenticdriving"]
            for section in ("stop_sign", "semantic_takeover"):
                if isinstance(harness.get(section), dict):
                    harness[section]["synchronous"] = True
            if isinstance(config.get("perception", {}).get("disagreement_vlm"), dict):
                config["perception"]["disagreement_vlm"]["synchronous"] = True
        selector = config["agenticdriving"]["recovery_selector"]
        unknown = sorted(set(self.system2) - set(selector))
        if unknown:
            raise KeyError(f"recovery_selector has no {unknown}")
        selector.update(self.system2)
        for dotted, value in self.overrides.items():
            *parents, leaf = dotted.split(".")
            node = config
            for key in parents:
                node = node[key]
            if leaf not in node:
                raise KeyError(f"config has no {dotted}")
            node[leaf] = value
        path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))

    def prepare(self, library: Path, episodes: Sequence[str], label: str = "") -> CarlaJob:
        """Write a run directory for ``episodes`` under ``library``; nothing is started."""
        library = Path(library).resolve()
        stamp = datetime.now().strftime("%m%d_%H%M%S")
        run = self.root / f"{label or library.name}_{stamp}"
        run.mkdir(parents=True, exist_ok=False)
        self._write_config(run / "config.yaml")
        (run / "episodes_requested.json").write_text(json.dumps({"episodes": list(episodes)}, indent=1) + "\n")
        overlay = bridge.write_overlay(run / "overlay")
        env = {"PYTHONPATH": overlay["PYTHONPATH"], "RELAY_LIBRARY": str(library),
               "RELAY_TRACE_DIR": str(run / "relay_trace"), "CLAUDE_DYNAMIC_QUEUE": "1",
               "PERSISTENT_VLM_WORKER": "0", "NUMBA_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1"}
        if self.reproducible:
            env.update({"LEADERBOARD_LIDAR_NO_DROPOFF": "1", "DETERMINISTIC_SPEEDOMETER": "1",
                        "CARLA_REPRO_RELOAD": "1", "LEADERBOARD_REPRO_NO_WIND": "1",
                        # fixed tick count (animation phase stays fixed), wall-clock gaps
                        # so large-map tiles finish streaming before actors spawn
                        "CARLA_ROUTE_PREFLIGHT_TICKS": "100", "CARLA_WARMUP_SLEEP_SEC": "0.1",
                        "CARLA_PREFLIGHT_SPECTATOR_Z": "2", "CARLA_PREFLIGHT_TEMP_HERO": "1",
                        # wait until road/road-line collision along the route start stops changing
                        "CARLA_PREFLIGHT_GROUND_PROBE": "1", "CARLA_PREFLIGHT_PROBE_TICKS": "1500",
                        "CARLA_PREFLIGHT_PROBE_STABLE_SEC": "90",
                        # workers: cudnn.benchmark off + fixed seeds; iLQR without wall-clock cap
                        "TORCH_DETERMINISTIC": "1", "ILQR_NO_TIME_LIMIT": "1",
                        # server-only HOME whose Engine.ini turns off async level/texture streaming
                        "CARLA_SERVER_HOME": str(RELAY_ROOT / "carla_config" / "home")})
        cmd = [self.python, "-u", str(self.agenticdriving / SUPERVISOR), str(run),
               "--gpus", *map(str, self.gpus), "--instances-per-gpu", str(self.instances_per_gpu),
               "--base-port", str(self.base_port), "--tm-base", str(self.tm_base),
               "--simulation-time-limit-sec", str(self.simulation_time_limit_sec), "--dynamic-queue",
               "--poll-interval", "10", "--startup-timeout", "900", "--stall-timeout", "300"]
        (run / "relay_job.json").write_text(json.dumps(
            {"library": str(library), "episodes": list(episodes), "command": cmd, "env": env,
             "traffic_seed": self.traffic_seed, "system2": self.system2, "overrides": self.overrides,
             "reproducible": self.reproducible},
            indent=1) + "\n")
        return CarlaJob(run, cmd, env, list(episodes), str(library))

    def launch(self, job: CarlaJob) -> subprocess.Popen:
        """Start the supervisor for a prepared job (detached); the caller waits for it or polls the run directory."""
        import yaml

        backend = yaml.safe_load((job.run_dir / "config.yaml").read_text())["agenticdriving"]["recovery_selector"]["backend"]
        if backend == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set: System 2 cannot run (or use backend claude_cli)")
        env = dict(os.environ)
        for k in list(env):
            if k.startswith("BRIDGEDRIVE_") or k in ("CUDA_VISIBLE_DEVICES", "OUT_DIR"):
                env.pop(k)
        env.update(job.env)
        env["PYTHONPATH"] = os.pathsep.join(p for p in (job.env["PYTHONPATH"], os.environ.get("PYTHONPATH")) if p)
        log = open(job.run_dir / "supervisor.log", "ab", buffering=0)
        return subprocess.Popen(job.command, env=env, cwd=self.agenticdriving, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    @staticmethod
    def results(run_dir: Path) -> List[Result]:
        """Route-level results of a finished run, in the form the install rule reads.

        c_1 is recovery commits per kilometre driven and c_2 the time spent
        inside recovery primitives, both read from the episode's own log.
        """
        import numpy as np

        from relay.e0.index import load_outcomes
        from relay.sim.segments import recovery_segments
        from relay.sim.trace import FRAME_DT, load_episode

        run_dir = Path(run_dir)
        out: List[Result] = []
        for row in load_outcomes(run_dir):
            outcome = ("success" if row.success else
                       "collision" if row.category.startswith("collision") else "stall")
            per_km, in_recovery = None, 0.0
            try:
                trace = load_episode(run_dir / "episodes" / row.episode)
                segs = recovery_segments(trace)
                in_recovery = sum(s.hold_frames for s in segs) * FRAME_DT
                xy = np.asarray(trace.pose_xyyaw)[:, :2]
                km = float(np.linalg.norm(np.diff(xy[np.isfinite(xy).all(axis=1)], axis=0), axis=1).sum()) / 1000.0
                per_km = len(segs) / km if km > 0.05 else None
            except (OSError, ValueError, KeyError, IndexError):
                pass                                   # a route that never started leaves no log
            out.append(Result(case=row.episode, primitive="", seed=0, draw="onboard", outcome=outcome,
                              status=row.status, reason=row.category, duration_s=in_recovery,
                              triggers_per_km=per_km))
        return out

    def prepare_pair(self, current: Path, candidate: Path, episodes: Sequence[str], label: str = "") -> List[CarlaJob]:
        """Two jobs on the same routes: the installed library and the candidate (ports kept apart)."""
        first = self.prepare(current, episodes, f"{label or 'confirm'}_current")
        from dataclasses import replace

        other = replace(self, base_port=self.base_port + 100, tm_base=self.tm_base + 100)
        return [first, other.prepare(candidate, episodes, f"{label or 'confirm'}_candidate")]


def confirm(current_run: Path, candidate_run: Path, target: Sequence[str],
            thresholds: Thresholds = Thresholds()) -> Verdict:
    """The install rule on two finished CARLA runs of the same routes.

    ``target`` names the routes whose failures the candidate was installed
    for; every other route present in both runs is a regression route.
    """
    sides = []
    cur = {r.case: r for r in CarlaRunner.results(current_run)}
    new = {r.case: r for r in CarlaRunner.results(candidate_run)}
    common = sorted(set(cur) & set(new))
    missing = sorted(set(target) - set(common))
    if missing:
        raise ValueError(f"target routes without a result in both runs: {missing}")
    for table in (cur, new):
        sides.append(Side([table[e] for e in common if e in set(target)],
                          [table[e] for e in common if e not in set(target)]))
    paired = Paired(sides[0], sides[1], rollouts=2 * len(common))
    verdict = judge(Candidate("", "range", ""), paired, thresholds)      # route-level: no trace prediction to check
    verdict.note = f"{len(sides[0].target)} target and {len(sides[0].regression)} regression routes"
    return verdict
