"""creep_back: stop, then back straight up at walking pace to make room.

The heading is preserved, unlike `back`, which swings the nose.
"""
from relay.library import ABORT, EXIT, START, Arg, Edge, Primitive

ARGS = [
    Arg("speed_mps", "m/s", range=(0.5, 2.0), envelope=(0.2, 3.0), default=1.2,
        doc="reverse speed"),
    Arg("distance_m", "m", range=(1.0, 3.0), envelope=(0.5, 8.0), default=2.4,
        doc="distance to back up"),
]

PARAMS = dict(
    stop_gap_m=1.0,      # keep at least this much between the rear bumper and an object
    decel_mps2=8.0,      # stop quickly before changing direction
)


def _gap_behind(ro, scene):
    return scene.free_distance(ro.x, ro.y, ro.heading, backward=True) - 0.5 * ro.limits.length_m


def room_behind(ro, scene, a, p):
    return _gap_behind(ro, scene) > p.stop_gap_m + 0.5


def obstacle_near(ro, scene, a, p):
    return _gap_behind(ro, scene) <= p.stop_gap_m


def stop(ro, scene, a, p):
    ro.stop(decel=p.decel_mps2)


def back(ro, scene, a, p):
    ro.drive(-a.speed_mps, distance=a.distance_m)


def halt(ro, scene, a, p):
    ro.stop(decel=p.decel_mps2)


PRIMITIVE = Primitive(
    name="creep_back",
    doc="stop, then back straight up at low speed",
    args=ARGS,
    params=PARAMS,
    edges=[
        Edge(START, stop, guard=room_behind),
        Edge(START, ABORT, note="no room behind"),
        Edge(stop, back),
        Edge(back, halt, guard=obstacle_near, interrupt=True),
        Edge(back, halt),
        Edge(halt, EXIT),
    ],
)
