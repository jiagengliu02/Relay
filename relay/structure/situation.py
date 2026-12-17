"""What happened in CARLA at a failure, in words for the proposer.

The proxy trace shows what the library does at the failed scene; it does not show why
the scene was chosen.  This module says it: what kind of failure the CARLA route ended in,
and, for a stuck route, the ground truth ``tools/locate_stuck.py`` read off the CARLA log
at that frame (the blocker, the adjacent lane and its gap, what the library and the
planner answered, what the vehicle did instead).  The proposer needs it to tell a
primitive that wrongly refuses from one that rightly refuses.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Dict, Optional, Tuple

from relay.paths import ARTIFACTS
from relay.sim.cases import CARLA_PREFIX, Case

_LB = {
    "no_trajectory": "the library planned no trajectory for any argument profile (it declined)",
    "verifier_pass": "the library planned trajectories and the onboard verifier accepted at least one",
    "verifier_fail": "the library planned trajectories but the onboard verifier rejected them all",
    "not_offered": "the primitive was not among the options the harness offered at this moment",
}


def _run_of(case: Case) -> Tuple[str, str]:
    """(hand-over eval name, run directory name) of a case from a hand-over run, else ("", "")."""
    if not case.source.startswith(CARLA_PREFIX):
        return "", ""
    parts = case.source[len(CARLA_PREFIX):].split("/")
    return (parts[0], parts[1]) if len(parts) == 2 else ("", "")


@lru_cache(maxsize=16)
def _located(name: str) -> Dict[Tuple[str, int], dict]:
    path = ARTIFACTS / "handover" / name / "stuck_frames.jsonl"
    if not path.exists():
        return {}
    return {(r["run"], int(r["frame"])): r for r in map(json.loads, open(path))}


def located_frame(case: Case) -> Optional[dict]:
    name, run = _run_of(case)
    return _located(name).get((run, case.frame)) if name else None


def _num(v, unit: str, fmt: str = "{:.1f}") -> str:
    if v is None:
        return "unknown"
    if v == "inf" or (isinstance(v, float) and v == float("inf")):
        return "unbounded (no moving vehicle reaches it)"
    return fmt.format(v) + unit


def describe(case: Case) -> str:
    """The "# What happened in CARLA" section of the brief ("" when nothing is known)."""
    if case.must_progress:
        lines = [
            "# What happened in CARLA",
            "Failure type: STUCK. The route did not end in a collision: the vehicle stood behind a blockage "
            "until the time ran out, because no recovery got it past. This scene is one of the moments where, "
            f"by the simulator's ground truth, `{case.primitive}` could have got it out, yet it did not happen.",
            f"Here a decline of `{case.primitive}` (abort, not applicable, every profile rejected by the onboard "
            "verifier) counts as a failure, exactly like a collision. A repair must make the primitive get the "
            "vehicle past the blockage when the conditions below hold, and must still decline where there is "
            "nothing to pass or no gap (the regression scenes check that).",
        ]
        f = located_frame(case)
        if f:
            lines += [
                "Ground truth at this frame (CARLA log, not visible to primitive code). The frame was located "
                "because the ego was stopped (< 0.5 m/s) behind a static blocker within 30 m, with a drivable "
                "lane on the left whose gap was at least 10 s, and the route still did not get out:",
                f"- ego speed {_num(f.get('speed_mps'), ' m/s')}, lateral offset from the route-lane centre "
                f"{_num(f.get('lateral_offset_m'), ' m')} (negative = left; the route lane is the one at hand-over)",
                f"- static blocker in the route lane {_num(f.get('blocker_ahead_m'), ' m')} ahead "
                f"(ego centre to the blocker's rear, props taken as 1x1 m; {len(f.get('blocker_ids') or [])} objects)",
                f"- left lane: {f.get('left_lane', 'unknown')}; gap before a moving vehicle reaches the borrowed "
                f"stretch: {_num(f.get('gap_s'), ' s')}",
                f"- library: {_LB.get(f.get('lb'), f.get('lb') or 'unknown')}"
                + (f" ({f.get('lb_feasible')} profiles passed, best score {f.get('lb_score')})"
                   if f.get("lb_feasible") else ""),
                f"- the vehicle committed `{f.get('committed') or 'nothing'}` instead"
                + ("; the planner declined every recovery option" if f.get("vlm_declined_all") else ""),
            ]
        return "\n".join(lines)
    if case.implicated:
        return ("# What happened in CARLA\n"
                f"Failure type: COLLISION ({case.category or 'collision'}). In the CARLA run this maneuver was "
                "executing, or had ended less than 1 s before, when the vehicle collided. The collision may still "
                "have been set up by an earlier decision; the trace shows what this primitive does from here.")
    return ""
