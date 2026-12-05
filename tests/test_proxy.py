"""Proxy vehicle: needs the calibration artifacts (python -m relay.sim.calibrate)."""
import math

import numpy as np
import pytest

from relay.paths import ARTIFACTS, STAGED_RUNS
from relay.sim.vehicle import HISTORY, Vehicle, VehicleState

PROXY = ARTIFACTS / "proxy"
pytestmark = pytest.mark.skipif(not (PROXY / "speed_model.npz").exists(), reason="proxy not calibrated")


@pytest.fixture(scope="module")
def vehicle():
    return Vehicle.load(PROXY)


def run(vehicle, state, ticks, throttle=0.0, brake=0.0, steer=0.0, reverse=False):
    for _ in range(ticks):
        state = vehicle.step(state, throttle, brake, steer, reverse)
    return state


def test_launch_and_brake(vehicle):
    s = run(vehicle, VehicleState.at(brake=1.0), 40, throttle=1.0)
    assert 9.0 < s.v[0] < 11.5                       # CARLA reaches 9.8-10.5 m/s after 2 s of full throttle
    assert s.x[0] > 6.0 and abs(s.y[0]) < 1e-6
    stopped = run(vehicle, s, 60, brake=1.0)
    assert stopped.v[0] < 0.05


def test_stays_at_rest_on_the_brake(vehicle):
    s = run(vehicle, VehicleState.at(brake=1.0), 40, brake=1.0)
    assert abs(s.v[0]) < 0.05 and abs(s.x[0]) < 0.05


def test_steer_right_increases_yaw(vehicle):
    s = run(vehicle, VehicleState.at(v=5.0, throttle=0.5), 20, throttle=0.5, steer=0.3)
    assert s.yaw[0] > math.radians(5.0) and s.y[0] > 0.0
    assert 0.0 < s.delta[0] <= math.radians(0.3 * vehicle.p.max_steer_deg) + 1e-9


def test_steering_rack_lags(vehicle):
    s = vehicle.step(VehicleState.at(v=5.0), 0.0, 0.0, 1.0)
    assert s.delta[0] < math.radians(vehicle.p.steer_rate_dps) * 0.05 + 1e-9


def test_reverse_moves_backward(vehicle):
    s = run(vehicle, VehicleState.at(brake=1.0), 40, throttle=0.6, reverse=True)
    assert s.v[0] < -0.3 and s.x[0] < -0.2


def test_rolling_against_the_gear_slows_first(vehicle):
    s = run(vehicle, VehicleState.at(v=3.0), 4, throttle=1.0, reverse=True)
    assert 0.0 <= s.v[0] < 3.0


def test_batched_rollouts_match_single_ones(vehicle):
    both = run(vehicle, VehicleState.at(v=[2.0, 6.0]), 20, throttle=np.array([1.0, 0.0]),
               brake=np.array([0.0, 1.0]), steer=np.array([0.2, -0.2]))
    one = run(vehicle, VehicleState.at(v=6.0), 20, brake=1.0, steer=-0.2)
    assert both.thr_hist.shape == (2, HISTORY)
    assert np.allclose([both.x[1], both.y[1], both.yaw[1], both.v[1]], [one.x[0], one.y[0], one.yaw[0], one.v[0]])


@pytest.mark.skipif(not STAGED_RUNS.exists(), reason="Route 21 staged runs not available")
def test_route21_counter_steer_outcomes(vehicle):
    from relay.sim.validate import check, load_run, verdict
    results = [check(vehicle, load_run(STAGED_RUNS / name)) for name in ("t1_cs05", "t1_cs10")]
    assert results[0]["predict"]["aborted_row"] == results[0]["carla"]["aborted_row"] == 5
    assert results[1]["predict"]["aborted_row"] is None
    assert verdict(results)["go"]
