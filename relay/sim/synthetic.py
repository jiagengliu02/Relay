"""Hand-built scenes for tests and smoke runs (no logs and no map needed).

A synthetic case has ``source="synthetic"`` and names its scene in ``episode``.
The worlds have the same two views as a logged one: ``perceived`` is what the
primitive is shown, ``truth`` what the ego can touch.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List

from relay.library.scene import Ego, Limits, Obj, Scene, straight_lane
from relay.sim.cases import Case
from relay.sim.scenes import LoggedWorld, _Track

SOURCE = "synthetic"
_HALF = 0.5 * Limits().length_m


def _world(name: str, tracks: List[_Track], speed: float = 0.0, left: bool = True) -> LoggedWorld:
    base = Scene(Ego(speed), straight_lane(), left=straight_lane(-3.5, flow="opposing") if left else None)
    return LoggedWorld(name, 0, base, tuple(tracks), (0.0, 0.0, 0.0))


def _box(id: str, ahead_of_bumper: float, size: float = 1.0, vy: float = 0.0, kind: str = "static") -> Obj:
    return Obj(id, kind, 0.0, _HALF + ahead_of_bumper + 0.5 * size, length_m=size, width_m=size, vy=vy)


SCENES: Dict[str, Callable[[], LoggedWorld]] = {
    # nothing ahead
    "open_road": lambda: _world("open_road", []),
    # a wall well beyond the longest creep
    "far_wall": lambda: _world("far_wall", [_Track(_box("wall", 9.0), 0.0, -math.inf)]),
    # something the vehicle never perceives, 1.7 m ahead: any creep longer than that hits it
    "hidden_post": lambda: _world("hidden_post", [_Track(_box("post", 1.7, 0.4), 0.0, math.inf)]),
    # a cyclist riding toward the car: the stop gap is too small for the closing speed
    "cyclist": lambda: _world("cyclist", [_Track(_box("cyclist", 3.4, 0.6, vy=-3.0, kind="vehicle"), 0.0,
                                                 -math.inf)]),
    "cyclist_far": lambda: _world("cyclist_far", [_Track(_box("cyclist", 4.5, 0.6, vy=-3.0, kind="vehicle"), 0.0,
                                                         -math.inf)]),
    # a slow walker the current stop gap copes with
    "walker": lambda: _world("walker", [_Track(_box("walker", 4.0, 0.6, vy=-1.5, kind="pedestrian"), 0.0,
                                               -math.inf)]),
}


def world(case: Case) -> LoggedWorld:
    try:
        return SCENES[case.episode]()
    except KeyError:
        raise ValueError(f"no synthetic scene {case.episode!r}; known: {sorted(SCENES)}") from None


def creep_cases() -> List[Case]:
    return [Case(name, 0, "creep", {}, SOURCE) for name in SCENES]
