from relay.sim.prefix_replay import compare


def _rec(step, ego_xy, other_xy, ego_id=1, other_id=2, throttle=0.5):
    return {"step": step, "ego_id": ego_id,
            "control": {"throttle": throttle, "steer": 0.0, "brake": 0.0},
            "actors": [[ego_id, "vehicle.lincoln.mkz_2020", *ego_xy, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                       [other_id, "vehicle.audi.tt", *other_xy, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]}


def test_identical_logs_have_no_difference():
    log = [_rec(i, (i, 0.0), (10.0, i)) for i in range(1, 6)]
    res = compare(log, [dict(r) for r in log])
    assert res["first_control_diff"] is None and res["first_state_diff"] is None
    assert res["max_ego_m"] == 0.0 and res["max_other_m"] == 0.0


def test_actor_ids_may_differ_between_runs():
    a = [_rec(i, (i, 0.0), (10.0, i)) for i in range(1, 4)]
    b = [_rec(i, (i, 0.0), (10.0, i), ego_id=7, other_id=8) for i in range(1, 4)]
    assert compare(a, b)["first_state_diff"] is None


def test_divergence_is_located_and_split_by_ego():
    a = [_rec(i, (i, 0.0), (10.0, i)) for i in range(1, 6)]
    b = [_rec(i, (i + (0.5 if i >= 4 else 0.0), 0.0), (10.0, i), throttle=0.5 if i < 3 else 0.2)
         for i in range(1, 6)]
    res = compare(a, b)
    assert res["first_control_diff"] == 3
    assert res["first_state_diff"] == 4
    assert res["max_ego_m"] == 0.5 and res["max_other_m"] == 0.0
