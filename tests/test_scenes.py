"""Scenes rebuilt from the E_0 logs (needs the run, the CARLA Python module and the Town13 map)."""
import pytest

from relay.library import load_library
from relay.paths import ARTIFACTS, CARLA_ROOT, E0_RUN, LIBRARY_ROOT

pytest.importorskip("carla")
EPISODE, FRAME = "Base_CustomObstacles_0021", 608        # Route 21: construction in a two-way road
pytestmark = pytest.mark.skipif(
    not (E0_RUN / "episodes" / EPISODE).exists()
    or not (CARLA_ROOT / "CarlaUE4/Content/Carla/Maps/Town13/OpenDrive/Town13.xodr").exists(),
    reason="E_0 run or Town13 map not available")


@pytest.fixture(scope="module")
def world():
    from relay.sim.scenes import logged_world
    return logged_world(EPISODE, FRAME)


def test_lanes_and_obstruction_of_route_21(world):
    sc = world.perceived(0.0)
    assert sc.route_lane.width_m == pytest.approx(2.75) and abs(sc.route_lane.center.project((0, 0))[1]) < 0.5
    assert sc.left is not None and sc.left.flow == "opposing" and sc.left.drivable
    assert sc.right is None or not sc.right.drivable                  # a shoulder, not a lane
    span = sc.obstruction(sc.route_lane, sc.route_lane.center.project((0, 0))[0])
    assert span is not None and 5.0 < span.rear_s - sc.route_lane.center.project((0, 0))[0] < 12.0
    assert "lane_bypass" in load_library(LIBRARY_ROOT / "v0000").menu(sc)


def test_truth_has_everything_perception_finds_later(world):
    seen, real = world.perceived(0.0), world.truth(0.0)
    assert {o.id for o in seen.objects} < {o.id for o in real.objects}
    late = [k for k in world.tracks if k.seen_from > 0.0]
    assert late and all(k.obj.static or k.obj.speed >= 3.0 for k in late)
    assert {o.id for o in world.perceived(40.0).objects} == {o.id for o in world.truth(40.0).objects}


@pytest.mark.skipif(not (ARTIFACTS / "proxy" / "speed_model.npz").exists(), reason="proxy not calibrated")
def test_proxy_rollout_on_the_logged_scene(world):
    from relay.sim.proxy_env import run
    from relay.sim.vehicle import Vehicle
    lib = load_library(LIBRARY_ROOT / "v0000")
    ep = run(lib["lane_bypass"], world.perceived, dict(side="left"), truth=world.truth,
             vehicle=Vehicle.load(ARTIFACTS / "proxy"), speed=world.base.ego.speed_mps)
    assert ep.outcome in ("success", "stall", "collision", "off_road")
    assert ep.outcome == "success" and ep.ticks[-1].y > 40.0, (ep.status, ep.reason)
