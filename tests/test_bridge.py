"""The inference-time bridge on hand-built harness inputs (no CARLA)."""
import json
import math
import os
import subprocess
import sys
import types

import numpy as np
import pytest

from relay.library import LibraryStore, bridge
from relay.paths import RELAY_ROOT
from relay.sim.carla_runner import CarlaRunner


def harness_input(yaw=0.7, ahead_m=9.0, local=False):
    """Ego at (100, 50) heading ``yaw``; a stopped car ahead; an opposing lane on the left, nothing on the right."""
    ys = np.linspace(0.0, 60.0, 61)
    source = np.stack([np.zeros_like(ys), ys], axis=1)
    left = np.stack([-3.5 * np.ones_like(ys), ys], axis=1)
    info = {"ego_pos": [100.0, 50.0, 0.0], "ego_rot": [0.0, 0.0, yaw], "ego_velo": 0.0, "frame": 7,
            "adjacent_lane_flows": {
                "left": {"flow": "opposing", "source_centerline_local_xy": source.tolist(),
                         "target_centerline_local_xy": left.tolist(), "lane_width_m": 3.5},
                "right": {"flow": "none"}}}
    forward = np.array([math.cos(yaw), math.sin(yaw)])
    car = np.array([100.0, 50.0]) + ahead_m * forward + 1.0 * np.array([-forward[1], forward[0]])
    agent = {"object_type": "vehicle", "agent_pos_world": [*car.tolist(), 0.0], "agent_extent": [4.5, 2.0],
             "agent_heading": yaw + 0.2, "agent_vel_vec": (2.0 * forward).tolist()}
    if local:
        agent["agent_pos_local"] = [1.0, ahead_m]
    return info, [agent]


@pytest.fixture(scope="module")
def library():
    return LibraryStore().load("v0000")


def test_ladder_names():
    assert bridge.ladder_to_library("lane_bypass_left") == ("lane_bypass", {"side": "left"})
    assert bridge.ladder_to_library("lane_right") == ("lane_change", {"side": "right"})
    assert bridge.ladder_to_library("creep_back") == ("creep_back", {})
    assert bridge.ladder_to_library("teleport") == (None, {})


@pytest.mark.parametrize("local", [False, True])
def test_scene_is_built_in_the_ego_frame(local):
    info, agents = harness_input(local=local)
    scene = bridge.scene_from_info(info, {"agents": agents})
    (car,) = scene.objects
    assert (car.x, car.y) == pytest.approx((1.0, 9.0), abs=1e-6)       # 1 m right, 9 m ahead
    assert car.heading == pytest.approx(0.2) and (car.vx, car.vy) == pytest.approx((0.0, 2.0), abs=1e-6)
    assert scene.left is not None and scene.left.flow == "opposing" and scene.right is None
    assert scene.left.center.project((-3.5, 5.0))[1] == pytest.approx(0.0, abs=1e-6)
    assert scene.route_lane.center.project((0.0, -10.0))[0] > 0.0        # the lane reaches behind the ego


def test_scene_without_a_map_or_a_pose_still_plans():
    scene = bridge.scene_from_info({"ego_velo": None}, [{"agent_pos_local": [0.0, 6.0]}, "junk"])
    assert scene.left is None and scene.right is None and len(scene.objects) == 1
    assert bridge.scene_from_info({}, None).objects == ()


def test_plans_come_back_in_the_harness_format(library, tmp_path):
    info, agents = harness_input()
    agents[0]["agent_vel_vec"] = [0.0, 0.0]
    b = bridge.Bridge(library, tmp_path)
    traj, states = b.materialize(primitive_name="creep", info=info, privileged_info=agents, output_num_poses=6)
    assert traj.shape == states.shape == (bridge.MIN_POSES, 2) and traj.dtype == np.float32
    assert traj[-1, 1] > 0.5 and np.allclose(traj[-1], traj[-2]) and np.allclose(states[-1], 0.0)   # padded at rest
    long, _ = b.materialize(primitive_name="lane_bypass_left", info=info, privileged_info=agents, output_num_poses=6)
    assert len(long) > bridge.MIN_POSES and long[:, 0].min() < -1.0      # the whole plan, through the left lane
    assert b.materialize(primitive_name="lane_bypass_right", info=info, privileged_info=agents) is None
    with pytest.raises(KeyError):
        b.materialize(primitive_name="teleport", info=info)
    rows = [json.loads(line) for line in open(tmp_path / "primitives.jsonl")]
    assert [r["primitive"] for r in rows] == ["creep", "lane_bypass_left", "lane_bypass_right"]
    assert rows[0]["status"] == "exit" and rows[0]["library"] == library.digest and rows[2]["status"] != "exit"
    assert set(b.menu()) >= {"creep", "lane_bypass_left", "lane_bypass_right", "lane_left", "back_right"}


def test_patching_falls_back_for_primitives_the_library_lacks(library):
    module = types.SimpleNamespace(materialize_recovery_primitive=lambda **kw: ("harness", kw["primitive_name"]))
    b = bridge.Bridge(library)
    assert bridge.patch_module(module, b) and not bridge.patch_module(module, b)       # once only
    info, agents = harness_input()
    assert module.materialize_recovery_primitive(primitive_name="teleport", info=info) == ("harness", "teleport")
    out = module.materialize_recovery_primitive(primitive_name="brake", info=info, privileged_info=agents,
                                                output_num_poses=4)
    assert isinstance(out[0], np.ndarray)


def test_overlay_patches_on_import_only_when_enabled(tmp_path):
    pkg = tmp_path / "fake" / "agenticdriving"
    (pkg / "planners" / "fallback_rule_based").mkdir(parents=True)
    for d in (pkg, pkg / "planners", pkg / "planners" / "fallback_rule_based"):
        (d / "__init__.py").write_text("")
    (pkg / "planners" / "fallback_rule_based" / "provider.py").write_text(
        "def materialize_recovery_primitive(**kw):\n    return 'harness'\n")
    (pkg / "orchestrator.py").write_text(
        "from agenticdriving.planners.fallback_rule_based.provider import materialize_recovery_primitive\n")
    env_add = bridge.write_overlay(tmp_path / "overlay")
    code = ("import agenticdriving.orchestrator as o, agenticdriving.planners.fallback_rule_based.provider as p\n"
            "f = o.materialize_recovery_primitive\n"
            "print(getattr(f, '_relay_bridge', False), getattr(p.materialize_recovery_primitive, '_relay_bridge', False),"
            " f(primitive_name='teleport', info={}))")
    base = {k: v for k, v in os.environ.items() if k not in ("RELAY_LIBRARY", "RELAY_TRACE_DIR")}
    base["PYTHONPATH"] = os.pathsep.join([str(tmp_path / "fake"), env_add["PYTHONPATH"]])
    run = lambda env: subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                                     cwd=tmp_path, timeout=120)
    off = run(base)
    assert off.stdout.split() == ["False", "False", "harness"], off.stderr
    on = run({**base, "RELAY_LIBRARY": str(RELAY_ROOT / "library" / "v0000")})
    assert on.stdout.split() == ["True", "True", "harness"], on.stderr


def test_a_carla_job_is_prepared_not_started(tmp_path, monkeypatch):
    runner = CarlaRunner(gpus=(2, 3), root=tmp_path / "carla")
    job = runner.prepare(LibraryStore().path("v0000"), ["Base_CustomObstacles_0021"], label="smoke")
    assert json.loads((job.run_dir / "episodes_requested.json").read_text())["episodes"] == job.episodes
    assert (job.run_dir / "config.yaml").exists() and (job.run_dir / "overlay" / "sitecustomize.py").exists()
    assert job.env["RELAY_LIBRARY"].endswith("v0000") and job.command[-1] != "" and "--gpus" in job.command
    assert not any("KEY" in k for k in job.env)                          # no secret is written to disk
    assert not (job.run_dir / "supervisor.log").exists()

    def no_launch(*args, **kwargs):          # a test must never start CARLA, whatever the config's backend
        raise AssertionError("launch reached subprocess.Popen")

    monkeypatch.setattr(subprocess, "Popen", no_launch)
    import yaml

    if yaml.safe_load((job.run_dir / "config.yaml").read_text())["agenticdriving"]["recovery_selector"]["backend"] == "anthropic":
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        with pytest.raises(RuntimeError):             # System 2 needs the key: refused before anything starts
            runner.launch(job)


def test_the_install_rule_reads_two_carla_runs():
    from relay.paths import EVAL_RUN
    from relay.sim.carla_runner import confirm

    if not (EVAL_RUN / "episodes_requested.json").exists():
        pytest.skip("the evaluation run is not on this machine")
    results = CarlaRunner.results(EVAL_RUN)
    # E0000: 10 requested, 1032 never started (no record), 1019 re-run elsewhere -> 9 scored, 3 completed
    assert len(results) == 9 and {r.outcome for r in results} <= {"success", "collision", "stall"}
    assert sum(r.outcome == "success" for r in results) == 3
    assert any(r.triggers_per_km for r in results)
    failed = [r.case for r in results if r.outcome != "success"][:3]
    verdict = confirm(EVAL_RUN, EVAL_RUN, failed)                             # a run against itself changes nothing
    assert verdict.kind == "rejected" and not verdict.checks["target"] and verdict.checks["regression"]
    assert verdict.metrics["dS_tgt"] == 0.0 and verdict.metrics["dc1"] == 0.0
    with pytest.raises(ValueError):
        confirm(EVAL_RUN, EVAL_RUN, ["no_such_route"])


def test_the_harness_grid_and_specs_follow_the_library(tmp_path):
    lib = LibraryStore().load("v0000")
    lib.ranges["creep"] = {**lib.range_of("creep"), "speed_mps": (0.8, 1.6)}
    lib.ranges["back"] = {**lib.range_of("back"), "lateral_m": (0.4, 0.6)}
    b = bridge.Bridge(lib, tmp_path)
    spec = {"description": "crawl", "fixed_duration_sec": 1.5, "target_speed_mps": (0.5, 2.0)}
    assert b.spec_ranges("creep", spec)["target_speed_mps"] == (0.8, 1.6)
    profiles = b.profiles("creep", spec)
    assert profiles[0]["profile_kind"] == bridge.GRID_KIND and profiles[0]["relay_args"]["speed_mps"] == pytest.approx(1.2)
    assert all(p["target_speed_mps"] == p["relay_args"]["speed_mps"] for p in profiles)
    assert "lateral_distance_m" not in profiles[0]                 # the creep spec has no such number
    info, agents = harness_input(ahead_m=14.0)
    agents[0]["agent_vel_vec"] = [0.0, 0.0]
    traj, states = b.materialize_profile(action="creep", profile=profiles[1], info=info, privileged_info=agents)
    assert traj.shape[1] == 2 and float(states[:, 0].max()) <= 1.6 + 1e-6
    module = types.SimpleNamespace(
        materialize_recovery_primitive=lambda **kw: "harness",
        materialize_recovery_action_profile=lambda **kw: "harness",
        materialize_recovery_sequence=lambda **kw: "harness",
        build_temporal_profile_tree=lambda **kw: ["harness"],
        get_recovery_sequence_action_specs=lambda names=None, **kw: {
            "creep": dict(spec), "back_left": {"fixed_duration_sec": 5.0, "lateral_distance_m": (0.3, 1.5)},
            "teleport": {"fixed_duration_sec": 1.0}},
        recovery_lateral_distance_range=lambda name: (0.3, 1.5))
    assert len(bridge.patch_module(module, b)) == len(bridge.PATCHED)
    specs = module.get_recovery_sequence_action_specs(["creep", "back_left", "teleport"])
    assert specs["creep"]["target_speed_mps"] == (0.8, 1.6) and specs["back_left"]["lateral_distance_m"] == (0.4, 0.6)
    assert specs["teleport"] == {"fixed_duration_sec": 1.0}
    assert module.recovery_lateral_distance_range("back_right") == (0.4, 0.6)
    assert module.build_temporal_profile_tree(action="teleport", spec={}, budget=18) == ["harness"]
    assert module.build_temporal_profile_tree(action="back_left", spec=specs["back_left"], budget=18)[0][
        "lateral_distance_m"] == pytest.approx(0.5)
    harness_profile = {"profile_kind": "action_tree", "duration_sec": 1.5}
    assert module.materialize_recovery_action_profile(action="creep", profile=harness_profile, info=info) == "harness"
    two = [{"action": "creep", "target_speed_mps": 1.0}, {"action": "brake"}]
    assert module.materialize_recovery_sequence(steps=two, info=info) == "harness"
    one = module.materialize_recovery_sequence(steps=two[:1], info=info, privileged_info=agents, output_num_poses=6)
    assert isinstance(one[0], np.ndarray)
    rows = [json.loads(line) for line in open(tmp_path / "primitives.jsonl")]
    assert rows[-1]["args"]["speed_mps"] == pytest.approx(1.0)        # System 2's number reached the library


HARNESS_PY = "/data/jiageng/envs/fail2drive/bin/python"


def test_the_real_orchestrator_searches_the_library_grid(tmp_path):
    """AgenticDriving's own temporal tree search (the harness tree in use), with the overlay installed."""
    from relay.paths import AGENTICDRIVING_ROOT, HARNESS_CONFIG

    if (not (AGENTICDRIVING_ROOT / "agenticdriving" / "orchestrator.py").exists() or not os.path.exists(HARNESS_PY)
            or not HARNESS_CONFIG.exists()):
        pytest.skip("the harness tree, its environment or the evaluation's harness config is not on this machine")
    import inspect

    env_add = bridge.write_overlay(tmp_path / "overlay")
    code = 'import math\nimport numpy as np\n' + inspect.getsource(harness_input) + '''
import json, logging, types
import agenticdriving.orchestrator as O
from agenticdriving.verifiers import create_verifier
from relay.sim.verifier import harness_settings
cfg, _ = harness_settings()
info, agents = harness_input(ahead_m=14.0)
agents[0]["agent_vel_vec"] = [0.0, 0.0]
specs = O.get_recovery_sequence_action_specs(["creep", "back_left", "lane_bypass_left"])
names = list(specs)
fake = types.SimpleNamespace(
    recovery_explainer=types.SimpleNamespace(cfg=types.SimpleNamespace(temporal_tree_budget_per_primitive=18)),
    recovery_cfg=types.SimpleNamespace(), log=logging.getLogger("t"),
    verifier=create_verifier(types.SimpleNamespace(), plan_dt_sec=0.5, verifier_cfg=cfg),
    verifier_threshold=float(cfg["threshold"]), recovery_full_plan_dac=False, recovery_hd_map_endpoint_only=True)
fake._verifier_accepts = lambda s: O.Orchestrator._verifier_accepts(fake, s)
fake._verified_trajectory_offroad = lambda t, i, **k: O.Orchestrator._verified_trajectory_offroad(fake, t, i, **k)
fake._primitive_tier_gate_fails = lambda t, i: False
fake._materialize_recovery_action_profile = lambda **k: O.Orchestrator._materialize_recovery_action_profile(fake, **k)
res = O.Orchestrator._search_recovery_temporal_trees(fake, action_specs=specs, candidate_indices=list(range(len(names))),
        names=names, info=info, privileged_info=agents, output_num_poses=6, lateral_distance_ranges=None)
print(json.dumps({a: [r.eligible, len(r.leaves), [l.profile.get("profile_kind") for l in r.leaves]]
                  for a, r in res.items()}))
'''
    env = {k: v for k, v in os.environ.items() if k not in ("RELAY_LIBRARY", "RELAY_TRACE_DIR")}
    env.update(RELAY_LIBRARY=str(RELAY_ROOT / "library" / "v0000"), RELAY_TRACE_DIR=str(tmp_path / "trace"),
               PYTHONPATH=os.pathsep.join([str(AGENTICDRIVING_ROOT), env_add["PYTHONPATH"], str(RELAY_ROOT)]))
    run = subprocess.run([HARNESS_PY, "-c", code], env=env, capture_output=True, text=True, cwd=tmp_path, timeout=300)
    assert run.returncode == 0, run.stderr[-2000:]
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert set(out) == {"creep", "back_left", "lane_bypass_left"}
    for action, (eligible, n, kinds) in out.items():
        assert eligible and n >= 1 and set(kinds) == {bridge.GRID_KIND}, action
    logged = [json.loads(line) for line in open(tmp_path / "trace" / "primitives.jsonl")]
    assert len(logged) == sum(n for _, n, _ in out.values())          # every leaf was planned by the library
