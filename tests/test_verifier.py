"""The onboard verifier in the proxy and the argument grid it searches."""
import json
import math

import numpy as np
import pytest

from relay.library import LibraryStore
from relay.library.scene import Ego, Obj, Scene, straight_lane
from relay.library.search import grid, pick
from relay.paths import EVAL_RUN
from relay.sim import verifier as V
from relay.sim.cases import Case
from relay.sim.runner import DECLINE_CREDIT, ProxyRunner, Task


@pytest.fixture(scope="module")
def library():
    return LibraryStore().load("v0000")


def test_grid_is_nominal_first_and_capped(library):
    g = grid(library["creep"], {"speed_mps": (0.5, 2.0), "distance_m": (1.0, 3.0)})
    assert g[0] == {"speed_mps": 1.25, "distance_m": 2.0}                       # the middle of every range
    assert g[1:5] == [{"speed_mps": 0.5, "distance_m": 2.0}, {"speed_mps": 2.0, "distance_m": 2.0},
                      {"speed_mps": 1.25, "distance_m": 1.0}, {"speed_mps": 1.25, "distance_m": 3.0}]
    assert len(g) == 9 and len({tuple(sorted(p.items())) for p in g}) == 9
    assert len(grid(library["lane_bypass"])) == 18                              # 3^4 profiles cut at the budget
    assert grid(library["creep"], {"speed_mps": (1.0, 1.0), "distance_m": (2.0, 2.0)}) == [
        {"speed_mps": 1.0, "distance_m": 2.0}]                                  # a point range is one profile
    assert pick([({}, 0.9, False), ({}, 0.5, True), ({}, 0.7, True), ({}, 0.7, True)]) == 2
    assert pick([({}, 0.9, False)]) is None


def test_frames_round_trip():
    f = V.Frame(100.0, -20.0, 0.7)
    wx, wy = f.to_world([1.0, -2.0], [3.0, 10.0])
    lx, ly = f.to_local(wx, wy)
    assert np.allclose(lx, [1.0, -2.0]) and np.allclose(ly, [3.0, 10.0])
    fx, fy = f.to_world([0.0], [1.0])                      # one metre ahead is along the CARLA heading
    assert (fx[0] - 100.0, fy[0] + 20.0) == pytest.approx((math.cos(0.7), math.sin(0.7)))
    rx, ry = f.to_world([1.0], [0.0])                      # right is heading + 90 deg (CARLA is left-handed)
    assert (rx[0] - 100.0, ry[0] + 20.0) == pytest.approx((-math.sin(0.7), math.cos(0.7)))


def test_lane_probe_tiers():
    scene = Scene(Ego(0.0), straight_lane(), left=straight_lane(-3.5, flow="opposing"))
    probe = V.LaneProbe(scene, V.Frame())
    # the frame is the origin with yaw 0: world (x, y) = (forward, right)
    pts = np.array([[10.0, 0.0, 0.0], [10.0, -3.5, 0.0], [10.0, 2.1, 0.0], [10.0, 8.0, 0.0]])
    assert probe(pts).tolist() == [1.0, 1.0, 1.0, 0.0]          # in a lane, in the opposing lane, within 0.5 m
    d = probe.details(pts)
    assert d["lat_dev_m"][0] == pytest.approx(0.0) and d["lat_dev_m"][2] == pytest.approx(2.1)


def test_context_places_agents_in_the_world():
    scene = Scene(Ego(3.0), straight_lane(), objects=(Obj("car", "vehicle", 1.0, 10.0, heading=0.1, vy=2.0),))
    f = V.Frame(50.0, 50.0, math.pi / 2)                    # heading +y in CARLA
    ctx = V.context(scene, f, V.LaneProbe(scene, f))
    (a,) = ctx.info["privileged_agents"]
    assert a["agent_pos_world"][:2] == pytest.approx([49.0, 60.0])    # 10 m along +y, 1 m to the right (-x)
    assert a["agent_vel_vec"] == pytest.approx([0.0, 2.0], abs=1e-9)
    assert a["agent_heading"] == pytest.approx(math.pi / 2 + 0.1) and ctx.info["ego_velo"] == 3.0
    assert ctx.route_xy.shape[1] == 2


def _logged_and_proxy_creep_at_0024_225():
    """E0000, Base_CustomObstacles_0024 frame 225: the harness scored v0000's creep (relay_grid, speed 2.0 m/s,
    distance 2.0 m) 0.7011 with gates nc/dac/ttc_vru = 1 and soft ttc 1.0, ep 0.2826, lk 1.0."""
    if not (EVAL_RUN / "episodes_requested.json").exists():
        pytest.skip("the evaluation run is not on this machine")
    pytest.importorskip("carla")
    from relay.library import LibraryStore
    from relay.sim.cases import world_of
    from relay.sim.layout import episode_by_id

    ep = episode_by_id(EVAL_RUN, "0024")
    plan = next(ep.vlm_dir.glob("**/frame_0225_attempt_01_recovery_plan.json"))
    logged = json.loads(plan.read_text())["inference_result"]["first_action_evaluations"]["creep"]["temporal_search"]
    lib = LibraryStore().load("v0000")
    case = Case(ep.name, 225, "creep")
    world = world_of(case)
    frame, probe = V.frame_of(case, world)
    scene = world.perceived(0.0)
    ctx = V.context(scene, frame, probe)
    leaf = V.check_plan(lib["creep"], scene, logged["best_profile"]["relay_args"], dict(lib.range_of("creep")), ctx)
    return logged, leaf.check


def test_the_verifier_reproduces_the_logged_gates_progress_and_lane_keeping():
    logged, check = _logged_and_proxy_creep_at_0024_225()
    assert logged["best_profile"]["profile_kind"] == "relay_grid"
    assert check.gates == pytest.approx(logged["best_gates"])
    assert check.soft["ep"] == pytest.approx(logged["best_soft"]["ep"], abs=2e-3)
    assert check.soft["lk"] == pytest.approx(logged["best_soft"]["lk"])


@pytest.mark.xfail(strict=True, reason="open (2026-12-07): the proxy gives soft TTC 0.0 where the harness gave 1.0 "
                                       "(score 0.284 vs 0.701) at 0024 frame 225, ego 9 m/s in moving traffic; the "
                                       "other terms match, so the forecast of the surrounding vehicles differs")
def test_the_verifier_reproduces_the_logged_score():
    logged, check = _logged_and_proxy_creep_at_0024_225()
    assert check.score == pytest.approx(logged["best_score"], abs=2e-3) and check.accepted


def test_rollouts_go_through_the_verifier(library):
    store = LibraryStore()
    runner = ProxyRunner(workers=0)
    open_road = Case("open_road", 0, "creep", {}, "synthetic")
    cyclist = Case("cyclist", 0, "creep", {}, "synthetic")
    on, = runner.run(store.path("v0000"), [Task(open_road, 0, "default")])
    assert on.verifier["eligible"] and on.verifier["feasible"] >= 1 and on.outcome == "success"
    assert {k: on.args[k] for k in ("speed_mps", "distance_m")} in grid(library["creep"])     # a grid profile
    blocked, = runner.run(store.path("v0000"), [Task(cyclist, 0, "default")])
    assert blocked.status == "verifier_rejected" and blocked.score == DECLINE_CREDIT and not blocked.failed
    off, = ProxyRunner(workers=0, verifier=False).run(store.path("v0000"), [Task(cyclist, 0, "default")])
    assert off.status != "verifier_rejected" and off.verifier == {}
