"""creep: inch straight forward at walking pace, stopping short of anything ahead.

Used to close a gap, to show intent at an occluded merge, or to test whether a
blockage a few metres ahead has cleared.
"""
from relay.library import ABORT, EXIT, START, Arg, Edge, Primitive

ARGS = [
    Arg("speed_mps", "m/s", range=(0.5, 2.0), envelope=(0.2, 3.0), default=1.2,
        doc="crawl speed"),
    Arg("distance_m", "m", range=(1.0, 3.0), envelope=(0.5, 8.0), default=2.4,
        doc="distance to advance"),
]

PARAMS = dict(
    stop_gap_m=1.0,      # keep at least this much between the front bumper and an object
    decel_mps2=4.0,
)


def _gap_ahead(ro, scene):
    """Free distance in front of the front bumper."""
    return scene.free_distance(ro.x, ro.y, ro.heading) - 0.5 * ro.limits.length_m


def room_ahead(ro, scene, a, p):
    return _gap_ahead(ro, scene) > p.stop_gap_m + 0.5


def obstacle_near(ro, scene, a, p):
    return _gap_ahead(ro, scene) <= p.stop_gap_m


def slow(ro, scene, a, p):
    """Shed speed above the crawl speed before advancing."""
    if ro.speed > a.speed_mps:
        ro.drive(a.speed_mps, duration=(ro.speed - a.speed_mps) / p.decel_mps2, decel=p.decel_mps2)


def crawl(ro, scene, a, p):
    ro.drive(a.speed_mps, distance=a.distance_m)


def stop(ro, scene, a, p):
    ro.stop(decel=p.decel_mps2)


PRIMITIVE = Primitive(
    name="creep",
    doc="crawl straight forward at low speed and stop",
    args=ARGS,
    params=PARAMS,
    edges=[
        Edge(START, slow, guard=room_ahead),
        Edge(START, ABORT, note="no room ahead"),
        Edge(slow, crawl),
        Edge(crawl, stop, guard=obstacle_near, interrupt=True),
        Edge(crawl, stop),
        Edge(stop, EXIT),
    ],
)
