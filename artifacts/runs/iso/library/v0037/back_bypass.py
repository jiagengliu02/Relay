"""back_bypass: back straight up to make room, then pull forward around one side.

For a blockage the car has stopped too close to: reversing first gives the
forward arc enough length to clear it.  The car ends offset by `lateral_m`,
parallel to its original heading and moving forward.
"""
from relay.library import ABORT, EXIT, START, Arg, Choice, Edge, Primitive, side_sign

ARGS = [
    Choice("side", options=("left", "right"), doc="side to pass on"),
    Arg("lateral_m", "m", range=(1.0, 3.0), envelope=(0.5, 4.0), default=1.5,
        doc="sideways displacement of the forward arc"),
    Arg("back_m", "m", range=(2.0, 4.0), envelope=(1.0, 8.0), default=3.0,
        doc="distance to reverse before pulling around"),
]

PARAMS = dict(
    reverse_speed_mps=2.0,
    forward_speed_mps=4.0,
    pull_s=2.5,            # duration of the forward S-curve
    pull_split=0.6,        # share of it spent steering outward (the car is still accelerating)
    stop_gap_m=1.0,        # keep at least this much behind the rear bumper
    edge_margin_m=0.3,
    decel_mps2=8.0,
)


def _gap_behind(ro, scene):
    return scene.free_distance(ro.x, ro.y, ro.heading, backward=True) - 0.5 * ro.limits.length_m


def feasible(ro, scene, a, p):
    return (_gap_behind(ro, scene) > p.stop_gap_m + 0.5
            and scene.side_room(ro.xy, a.side) - p.edge_margin_m >= a.lateral_m)


def obstacle_near(ro, scene, a, p):
    return _gap_behind(ro, scene) <= p.stop_gap_m


def stop(ro, scene, a, p):
    ro.stop(decel=p.decel_mps2)


def back_up(ro, scene, a, p):
    ro.drive(-p.reverse_speed_mps, distance=a.back_m)


def pause(ro, scene, a, p):
    ro.stop(decel=p.decel_mps2)


def pull_around(ro, scene, a, p):
    ro.shift(side_sign(a.side) * a.lateral_m, speed=p.forward_speed_mps,
             duration=p.pull_s, split=p.pull_split)


PRIMITIVE = Primitive(
    name="back_bypass",
    doc="reverse, then drive forward around the obstacle on the chosen side",
    args=ARGS,
    params=PARAMS,
    edges=[
        Edge(START, stop, guard=feasible),
        Edge(START, ABORT, note="no room behind or on that side"),
        Edge(stop, back_up),
        Edge(back_up, pause, guard=obstacle_near, interrupt=True),
        Edge(back_up, pause),
        Edge(pause, pull_around),
        Edge(pull_around, EXIT),
    ],
)
