"""swerve: dodge sideways at the current speed, straighten, and brake to a stop.

For an obstacle that appears too close to stop for.  The vehicle ends offset by
`lateral_m` and parallel to its original heading.
"""
from relay.library import ABORT, EXIT, START, Arg, Choice, Edge, Primitive, side_sign

ARGS = [
    Choice("side", options=("left", "right"), doc="side to dodge toward"),
    Arg("lateral_m", "m", range=(0.5, 2.5), envelope=(0.2, 3.5), default=1.5,
        doc="sideways displacement"),
    Arg("dodge_s", "s", range=(0.8, 1.5), envelope=(0.5, 3.0), default=1.2,
        doc="time taken by the sideways move"),
]

PARAMS = dict(
    min_speed_mps=1.0,     # below this a steer input moves the car nowhere
    edge_margin_m=0.3,     # keep the body this far inside the drivable edge
    reach_share=0.9,       # the dodge must achieve at least this share of `lateral_m`
    decel_mps2=8.0,
)


def moving(ro, scene, a, p):
    return ro.speed >= p.min_speed_mps


def fits(ro, scene, a, p):
    return scene.side_room(ro.xy, a.side) - p.edge_margin_m >= a.lateral_m


def _sidestep(ro, a):
    return ro.shift(side_sign(a.side) * a.lateral_m, speed=ro.speed, duration=a.dodge_s)


def reachable(ro, scene, a, p):
    """The tyres can deliver the displacement in the time asked for."""
    return abs(_sidestep(ro.fork(), a)) >= p.reach_share * a.lateral_m


def can_dodge(ro, scene, a, p):
    return moving(ro, scene, a, p) and fits(ro, scene, a, p) and reachable(ro, scene, a, p)


def dodge(ro, scene, a, p):
    _sidestep(ro, a)


def stop(ro, scene, a, p):
    ro.stop(decel=p.decel_mps2)


PRIMITIVE = Primitive(
    name="swerve",
    doc="swerve around an obstacle on the chosen side, then stop",
    args=ARGS,
    params=PARAMS,
    edges=[
        Edge(START, dodge, guard=can_dodge),
        Edge(START, ABORT, note="too slow, no room on that side, or displacement out of reach"),
        Edge(dodge, stop),
        Edge(stop, EXIT),
    ],
)
