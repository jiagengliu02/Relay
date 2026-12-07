"""Diagnosis step: evidence extraction, output parsing and prompt assembly (no model calls)."""
import json
from pathlib import Path

import pytest

from relay.diagnose import agent, evidence
from relay.diagnose.run import Config, episode_prompt, validate_episode
from relay.paths import ARTIFACTS
from relay.sim.layout import Episode

RUN = ARTIFACTS / "carla" / "v0000_sdv2_opus55med_hard10_1204_213930"
# Layout-aware (legacy res/0020_res.json or v2 episodes/<name>/result.json).
needs_run = pytest.mark.skipif(not Episode(RUN, "Base_CustomObstacles_0020").result.exists(),
                               reason="E0000 CARLA run not on this machine")


def test_last_json_block_takes_the_final_block_and_tolerates_schema_comments():
    text = 'report\n```json\n{"a": 1}\n```\nmore\n```json\n{"b": 2, // note\n "c": [1]}\n```'
    assert agent.last_json_block(text) == {"b": 2, "c": [1]}
    assert agent.last_json_block("no block") is None
    answer = '```json\n{"clusters": [{"id": "C1"}], "regression_set": []}\n```\nCorrection:\n```json\n{"clusters": ["C1"]}\n```'
    assert agent.last_json_block(answer, ("clusters", "regression_set"))["clusters"] == [{"id": "C1"}]


def test_validation_names_missing_fields():
    assert validate_episode(None) == ["no JSON"]
    ok = {"episode": "x", "outcome": {}, "events": [{k: 1 for k in ("id", "t_start", "type", "layer", "symptom", "should_do")}]}
    assert validate_episode(ok) == []
    bad = {"episode": "x", "events": [{"id": "e1"}]}
    problems = validate_episode(bad)
    assert "outcome" in problems and any("e1: missing symptom" in p for p in problems)


@needs_run
def test_summary_locates_the_recorded_collision_and_the_commits():
    s = evidence.summary(RUN, "0020")
    (hit,) = s["infraction_times"]
    assert hit["kind"] == "collisions_layout" and 23.5 < hit["closest_t"] < 25.5 and hit["distance_m"] < 1.0
    assert any(c["primitive"] == "lane_bypass_left" for c in s["commits"])
    assert any("route re-entry" in e["msg"] for e in s["events"])
    text = evidence.render_summary(s)
    assert "## System 2 queries" in text and "lane_bypass_left" in text


@needs_run
def test_prompt_carries_the_commands_and_skips_the_example_for_its_own_episode(tmp_path):
    cfg = Config(python="/x/python")
    p = episode_prompt(RUN, "0020", tmp_path, cfg)
    assert "/x/python -m relay.diagnose.evidence summary" in p and "Worked example" in p and '"episode"' in p
    assert "Worked example" not in episode_prompt(RUN, "0015", tmp_path, cfg)
