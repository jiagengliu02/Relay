"""The proposer is told what kind of CARLA failure it is repairing and what the log showed there."""
import json

from relay.sim.cases import Case
from relay.structure import situation


def test_stuck_case_reads_its_located_frame(tmp_path, monkeypatch):
    out = tmp_path / "handover" / "ev"
    out.mkdir(parents=True)
    (out / "stuck_frames.jsonl").write_text(json.dumps({
        "episode": "Base_X_0001", "run": "run_a", "frame": 120, "speed_mps": 0.0, "lateral_offset_m": -0.4,
        "blocker_ahead_m": 6.5, "blocker_ids": ["1", "2"], "left_lane": "drivable/opposing", "gap_s": 12.0,
        "lb": "no_trajectory", "lb_score": None, "lb_feasible": None, "vlm_declined_all": False,
        "committed": "wait"}) + "\n")
    monkeypatch.setattr(situation, "ARTIFACTS", tmp_path)
    situation._located.cache_clear()
    case = Case("Base_X_0001", 120, "lane_bypass", {"side": "left"}, "carla:ev/run_a", "stuck", True, True)
    text = situation.describe(case)
    assert "STUCK" in text and "counts as a failure" in text
    assert "6.5 m ahead" in text and "12.0 s" in text and "planned no trajectory" in text
    assert "committed `wait`" in text
    # a frame the locator did not write: the failure type is still stated
    other = Case("Base_X_0001", 999, "lane_bypass", {"side": "left"}, "carla:ev/run_a", "stuck", True, True)
    assert "STUCK" in situation.describe(other) and "Ground truth" not in situation.describe(other)


def test_unbounded_gap_written_as_a_string(tmp_path, monkeypatch):
    # tools/locate_stuck.py writes an unbounded gap as the string "inf"
    out = tmp_path / "handover" / "ev"
    out.mkdir(parents=True)
    (out / "stuck_frames.jsonl").write_text(json.dumps({
        "episode": "Base_X_0001", "run": "run_a", "frame": 7, "speed_mps": 0.0, "lateral_offset_m": 0.0,
        "blocker_ahead_m": 3.0, "blocker_ids": [], "left_lane": "drivable/opposing", "gap_s": "inf",
        "lb": "no_trajectory", "committed": "brake"}) + "\n")
    monkeypatch.setattr(situation, "ARTIFACTS", tmp_path)
    situation._located.cache_clear()
    case = Case("Base_X_0001", 7, "lane_bypass", {"side": "left"}, "carla:ev/run_a", "stuck", True, True)
    assert "unbounded" in situation.describe(case)


def test_collision_and_plain_cases():
    hit = Case("Base_X_0001", 50, "brake", {}, "carla:ev/run_a", "collision_vehicle", True)
    assert "COLLISION (collision_vehicle)" in situation.describe(hit)
    assert situation.describe(Case("Base_X_0001", 50, "brake")) == ""
