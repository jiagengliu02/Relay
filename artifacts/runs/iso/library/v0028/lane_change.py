"""lane_change: move one lane over (same direction of travel) and stay there."""
from relay.library import ABORT, EXIT, START, Arg, Choice, Edge, Primitive

ARGS = [
    Choice("side", options=("left", "right"), doc="lane to move into"),
    Arg("speed_mps", "m/s", range=(4.0, 8.0), envelope=(2.0, 12.0), default=6.0,
        doc="speed to reach during the change"),
    Arg("shift_s", "s", range=(2.5, 3.5), envelope=(1.5, 6.0), default=3.0,
        doc="time taken to move across"),
]

PARAMS = dict(
    behind_m=8.0,          # stretch behind the car that must also be free
    gap_margin_s=1.0,      # spare time before another vehicle reaches the stretch
    settle_s=1.0,          # straight travel in the new lane before handing back
)


def _move_over(ro, scene, a):
    ro.merge(scene.lane(a.side).center, a.speed_mps, duration=a.shift_s)


def lane_open(ro, scene, a, p):
    lane = scene.lane(a.side)
    return lane is not None and lane.drivable and lane.flow == "same"


def gap_free(ro, scene, a, p):
    """The stretch of the new lane the car will occupy stays free until it is there."""
    lane = scene.lane(a.side)
    probe = ro.fork()
    _move_over(probe, scene, a)
    s_lo = ro.rear_station(lane) - p.behind_m
    s_hi = probe.front_station(lane)
    return scene.time_until_occupied(lane, s_lo, s_hi) >= (probe.t - ro.t) + p.gap_margin_s


def can_change(ro, scene, a, p):
    return lane_open(ro, scene, a, p) and gap_free(ro, scene, a, p)


def shift(ro, scene, a, p):
    _move_over(ro, scene, a)


def settle(ro, scene, a, p):
    ro.follow(scene.lane(a.side).center, a.speed_mps, duration=p.settle_s)


PRIMITIVE = Primitive(
    name="lane_change",
    doc="change one lane to the chosen side and continue there",
    args=ARGS,
    params=PARAMS,
    edges=[
        Edge(START, shift, guard=can_change),
        Edge(START, ABORT, note="no free same-direction lane on that side"),
        Edge(shift, settle),
        Edge(settle, EXIT),
    ],
)
