"""Prefix replay in CARLA: start a rollout at a chosen step of a logged route.

A *source* run drives the whole route with the full stack and logs, per step, the
ego control and every actor's state (``repro_log.jsonl``,
adapters/carla_agent/logged_agenticdriving_agent.py). A *handover* run replays the
logged ego controls up to a step H, lets the stack warm up on the last W of
them, and hands it control at H (adapters/carla_agent/prefix_handover_agent.py).
Traffic Manager and the scenario behaviour trees run all along, so the other
actors still react to the ego after H. With rendering on, the world at H is the
logged one bit for bit.

Runs are launched straight through the route script
(scripts/baselines/run_sparsedrivev2_hard_all.sh), one route per run, without the
supervisor: the supervisor's restart logic misreads these runs as failed.

CLI (GPUs, simulator and System 2 calls are used; nothing runs on import):

  python -m relay.sim.prefix_replay source   --route R --library L --gpu 7 --port 30500
  python -m relay.sim.prefix_replay handover --source RUN --handover-step H --library L --gpu 7 --port 30500
  python -m relay.sim.prefix_replay compare  RUN_A RUN_B
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from relay.paths import AGENTICDRIVING_ROOT
from relay.sim.carla_runner import CarlaJob, CarlaRunner

ROUTE_SCRIPT = "scripts/baselines/run_sparsedrivev2_hard_all.sh"
AGENT_DIR = AGENTICDRIVING_ROOT / "adapters" / "carla_agent"
LOGGED_AGENT = AGENT_DIR / "logged_agenticdriving_agent.py"
HANDOVER_AGENT = AGENT_DIR / "prefix_handover_agent.py"
CONTROL_REPLAY_AGENT = AGENT_DIR / "control_replay_agent.py"
# Environment of the reproducibility preset that changes the world itself (CarlaRunner):
# every CARLA_* key (preflight, reload, server HOME) and the no-wind switch.
def _world_preset_key(key: str) -> bool:
    return key.startswith("CARLA_") or key == "LEADERBOARD_REPRO_NO_WIND"


# System 2 as in the v0000 full200 run.
SYSTEM2 = {"backend": "claude_cli", "model_id": "claude-opus-5-5", "claude_effort": "medium"}


def prepare(library: Path, route: str, label: str, gpu: int, port: int, tm_port: int,
            agent_file: Path, extra_env: Optional[Dict[str, str]] = None,
            sim_limit_sec: int = 180, system2: Optional[Dict[str, str]] = None,
            reproducible: bool = True, old_world: bool = False,
            overrides: Optional[Dict[str, object]] = None) -> CarlaJob:
    """Run directory (config, library overlay, run environment) for one route.

    ``reproducible`` switches the agent-side settings (synchronous VLM checks, no lidar
    dropoff, speedometer read at the tick, deterministic workers) and, unless
    ``old_world``, the world preset (map reload, no wind, long warm-up).
    ``old_world`` keeps the world setup of the runs made before that preset (no map
    reload, one warm-up tick, wind on): the setup under which the controls of those
    runs replay exactly.
    """
    runner = CarlaRunner(gpus=(gpu,), base_port=port, tm_base=tm_port, reproducible=reproducible,
                         simulation_time_limit_sec=sim_limit_sec,
                         system2=dict(SYSTEM2 if system2 is None else system2),
                         overrides=dict(overrides or {}))
    job = runner.prepare(library, [route], label)
    env = dict(job.env)
    if old_world:
        for key in [k for k in env if _world_preset_key(k)]:
            env.pop(key)
    env.update({
        "OUT_DIR": str(job.run_dir), "GPUS_SMI": str(gpu), "BASE_PORT": str(port),
        "TM_BASE": str(tm_port), "EPISODES_JSON": str(job.run_dir / "episodes_requested.json"),
        "CONFIG": str(job.run_dir / "config.yaml"), "AGENT_FILE": str(agent_file),
        "MAX_ROUTES": "0", "PERSISTENT_VLM_WORKER": "0", "RUN_NAME": label,
        "EPISODE_TIMEOUT_SEC": "7200", "EPISODE_TIMEOUT_GRACE_SEC": "30",
        "EVALUATOR_PYTHON": str(AGENTICDRIVING_ROOT / "scripts/evaluator_python_current_worktree.sh"),
    })
    if sim_limit_sec > 0:
        env["AGENTICDRIVING_SIM_TIME_LIMIT_SEC"] = str(sim_limit_sec)
    env.update(extra_env or {})
    job.env = env
    job.command = ["bash", str(AGENTICDRIVING_ROOT / ROUTE_SCRIPT)]
    (job.run_dir / "prefix_job.json").write_text(json.dumps(
        {"route": route, "library": str(library), "gpu": gpu, "port": port, "tm_port": tm_port,
         "command": job.command, "env": env}, indent=1) + "\n")
    return job


def run(job: CarlaJob) -> int:
    """Start the route script for a prepared job and wait for it; returns its exit code."""
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("BRIDGEDRIVE_") or k == "CUDA_VISIBLE_DEVICES":
            env.pop(k)
    env.update(job.env)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (job.env["PYTHONPATH"], os.environ.get("PYTHONPATH")) if p)
    started = time.time()
    with open(job.run_dir / "launcher.log", "ab", buffering=0) as log:
        proc = subprocess.Popen(job.command, env=env, cwd=AGENTICDRIVING_ROOT, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        (job.run_dir / "launcher.pid").write_text(str(proc.pid))
        rc = proc.wait()
    (job.run_dir / "launcher_done.json").write_text(json.dumps(
        {"exit": rc, "wall_sec": round(time.time() - started, 1)}) + "\n")
    return rc


# -- reading runs ---------------------------------------------------------------
def scenario_dir(run_dir: Path) -> Path:
    found = sorted(Path(run_dir).glob("episodes/*/scenarios/RouteScenario_*"))
    if len(found) != 1:
        raise FileNotFoundError(f"{run_dir}: expected one scenario dir, found {len(found)}")
    return found[0]


def repro_log(run_dir: Path) -> List[dict]:
    """Per-step log of a run: replay_log.jsonl of a control replay, else the episode's repro_log.jsonl."""
    path = Path(run_dir) / "replay_log.jsonl"
    if not path.exists():
        path = scenario_dir(run_dir) / "repro_log.jsonl"
    with open(path) as f:
        return [json.loads(line) for line in f]


def route_result(run_dir: Path) -> dict:
    """Leaderboard record of the run's single route: status, scores, infractions."""
    files = sorted(Path(run_dir).glob("res/*_res.json"))
    if not files:
        return {"status": "no result"}
    records = json.loads(files[0].read_text())["_checkpoint"]["records"]
    if not records:
        return {"status": "running"}
    record = records[0]
    infractions = {k: v for k, v in (record.get("infractions") or {}).items() if v}
    return {"status": record.get("status"), "scores": record.get("scores"), "infractions": infractions}


def first_departure(run_dir: Path, nominal: Sequence[str] = ("sparsedrivev2",)) -> Optional[int]:
    """First agent step (1-based) whose selected source is not the nominal planner."""
    from relay.sim.trace import load_episode

    trace = load_episode(scenario_dir(run_dir).parent.parent)
    for frame, src in zip(trace.frame, trace.source):
        if not any(str(src).startswith(n) for n in nominal):
            return int(frame) + 1
    return None


def controls_from_episode(scenario: Path, shard_log: Path) -> List[dict]:
    """Ego control of every agent step of a run made without repro_log.jsonl.

    throttle / steer / brake come from predictions/NNNNN.json (exact floats; the file
    with route timestamp t is agent step round(t / 0.05)); reverse comes from the
    shard log's controller lines (" rev=0|1"), one per step from step 2 on. Step 1
    is the brake the agent returns before its first plan. Checked against the
    repro_log.jsonl of a logged run: every step identical.
    """
    import re

    preds = {}
    for f in Path(scenario).glob("predictions/*.json"):
        d = json.loads(f.read_text())
        c = d["control"]
        preds[int(round(float(d["timestamp"]) / 0.05))] = (float(c["throttle"]), float(c["steer"]), float(c["brake"]))
    revs = [int(m.group(1)) for line in open(shard_log, errors="ignore")
            if "sparsedrivev2_pid src=" in line for m in [re.search(r" rev=(\d)", line)] if m]
    last = max(preds)
    if sorted(preds) != list(range(2, last + 1)) or len(revs) != last - 1:
        raise ValueError(f"{scenario}: steps 2..{last} expected, got {len(preds)} predictions and {len(revs)} log lines")
    out = [{"throttle": 0.0, "steer": 0.0, "brake": 1.0}]
    for step in range(2, last + 1):
        t, st, b = preds[step]
        out.append({"throttle": t, "steer": st, "brake": b, "reverse": bool(revs[step - 2])})
    for c in out:
        c.update(hand_brake=False, manual_gear_shift=False, gear=0)
        c.setdefault("reverse", False)
    return out


def compare(a: List[dict], b: List[dict]) -> dict:
    """Step of first difference in ego control / any actor state, and the largest gaps."""
    import numpy as np

    def keyed(log):
        order: Dict[str, List[int]] = {}
        for rec in log:
            for act in rec["actors"]:
                ids = order.setdefault(act[1], [])
                if act[0] not in ids:
                    ids.append(act[0])
        rank = {(t, i): n for t, ids in order.items() for n, i in enumerate(ids)}
        out = []
        for rec in log:
            ego = rec.get("ego_id")
            out.append({("ego" if act[0] == ego else (act[1], rank[(act[1], act[0])])): act
                        for act in rec["actors"]})
        return out

    ka, kb = keyed(a), keyed(b)
    n = min(len(a), len(b))
    first_ctrl = first_state = None
    ego_gap = other_gap = 0.0
    gaps = []
    for i in range(n):
        if first_ctrl is None and a[i]["control"] != b[i]["control"]:
            first_ctrl = i + 1
        ego_d = other_d = 0.0
        for key in set(ka[i]) & set(kb[i]):
            if first_state is None and ka[i][key][2:] != kb[i][key][2:]:
                first_state = i + 1
            d = float(np.linalg.norm(np.subtract(ka[i][key][2:5], kb[i][key][2:5])))
            if key == "ego":
                ego_d = d
            else:
                other_d = max(other_d, d)
        gaps.append((ego_d, other_d))
        ego_gap, other_gap = max(ego_gap, ego_d), max(other_gap, other_d)
    return {"steps": [len(a), len(b)], "first_control_diff": first_ctrl, "first_state_diff": first_state,
            "max_ego_m": ego_gap, "max_other_m": other_gap, "gaps": gaps}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("source", "handover", "replay"):
        p = sub.add_parser(name)
        p.add_argument("--library", required=True, type=Path)
        p.add_argument("--gpu", type=int, default=7)
        p.add_argument("--port", type=int, default=30500)
        p.add_argument("--tm-port", type=int, default=None)
        p.add_argument("--label", default="")
        p.add_argument("--sim-limit-sec", type=int, default=180)
        if name == "source":
            p.add_argument("--route", required=True)
        elif name == "replay":
            p.add_argument("--episode", required=True, type=Path,
                           help="episode dir of an earlier run (episodes/<route>), logged or not")
            p.add_argument("--shard-log", type=Path, help="its shard log; needed when it has no repro_log.jsonl")
            p.add_argument("--old-world", action="store_true",
                           help="world setup of the runs made before the reproducibility preset")
        else:
            p.add_argument("--source", required=True, type=Path, help="run dir of the source run")
        p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                       help="extra environment for the run (repeatable)")
        if name == "handover":
            p.add_argument("--handover-step", required=True, type=int)
            p.add_argument("--warmup-steps", type=int, default=40)
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    args = ap.parse_args(argv)

    if args.cmd == "compare":
        res = compare(repro_log(args.a), repro_log(args.b))
        res.pop("gaps")
        print(json.dumps(res, indent=1))
        return 0

    tm = args.tm_port or args.port + 200
    reproducible = True
    if args.cmd == "source":
        route, agent, extra = args.route, LOGGED_AGENT, {}
    elif args.cmd == "replay":
        route, agent, extra = args.episode.name, CONTROL_REPLAY_AGENT, {}
        reproducible = not args.old_world
    else:
        src = json.loads((args.source / "prefix_job.json").read_text())
        route = src["route"]
        controls = str(scenario_dir(args.source) / "repro_log.jsonl")
        agent = HANDOVER_AGENT
        extra = {"REPLAY_CONTROLS": controls, "HANDOVER_STEP": str(args.handover_step),
                 "WARMUP_STEPS": str(args.warmup_steps)}
    extra.update(kv.split("=", 1) for kv in args.env)
    label = args.label or f"prefix_{args.cmd}"
    job = prepare(args.library, route, label, args.gpu, args.port, tm, agent, extra, args.sim_limit_sec,
                  reproducible=reproducible, old_world=getattr(args, "old_world", False) and reproducible)
    if args.cmd == "replay":
        scen = next(args.episode.glob("scenarios/RouteScenario_*"))
        if (scen / "repro_log.jsonl").exists():
            controls = [json.loads(line)["control"] for line in open(scen / "repro_log.jsonl")]
        else:
            controls = controls_from_episode(scen, args.shard_log)
        path = job.run_dir / "source_controls.jsonl"
        path.write_text("".join(json.dumps({"control": c}) + "\n" for c in controls))
        job.env.update(REPLAY_CONTROLS=str(path), REPLAY_LOG=str(job.run_dir / "replay_log.jsonl"))
        meta = json.loads((job.run_dir / "prefix_job.json").read_text())
        meta.update(env=job.env, replayed_episode=str(args.episode))
        (job.run_dir / "prefix_job.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(job.run_dir, flush=True)
    rc = run(job)
    print(json.dumps({"run": str(job.run_dir), "exit": rc, "result": route_result(job.run_dir)}, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
