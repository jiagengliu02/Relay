"""back: stop, reverse along an arc so the car ends displaced to one side, stop.

Backing with the wheel turned moves the car toward `side` and swings the nose
the other way, which opens an angle around something directly ahead.
"""
import math

from relay.library import ABORT, EXIT, START, Arg, Choice, Edge, Primitive, side_sign

ARGS = [
    Choice("side", options=("left", "right"), doc="side the car moves toward while reversing"),
    Arg("lateral_m", "m", range=(0.3, 1.5), envelope=(0.1, 2.5), default=0.75,
        doc="sideways displacement at the end of the arc"),
]

PARAMS = dict(
    reverse_speed_mps=2.0,
    reverse_s=2.0,         # duration of the reversing arc
    stop_gap_m=1.0,        # keep at least this much behind the rear bumper
    decel_mps2=8.0,
)


def _gap_behind(ro, scene):
    return scene.free_distance(ro.x, ro.y, ro.heading, backward=True) - 0.5 * ro.limits.length_m


def room_behind(ro, scene, a, p):
    return _gap_behind(ro, scene) > p.stop_gap_m + 0.5


def obstacle_near(ro, scene, a, p):
    return _gap_behind(ro, scene) <= p.stop_gap_m


def _reverse(ro, steer_deg, a, p):
    ro.drive(-p.reverse_speed_mps, side_sign(a.side) * steer_deg, duration=p.reverse_s)


def _lateral_reached(ro, steer_deg, a, p):
    """Sideways displacement after reversing with this wheel angle and stopping."""
    probe = ro.fork()
    _reverse(probe, steer_deg, a, p)
    probe.stop(decel=p.decel_mps2)
    return abs((probe.x - ro.x) * math.cos(ro.heading) - (probe.y - ro.y) * math.sin(ro.heading))


def stop(ro, scene, a, p):
    ro.stop(decel=p.decel_mps2)


def reverse_arc(ro, scene, a, p):
    lo, hi = 0.0, ro.limits.max_steer_deg
    if _lateral_reached(ro, hi, a, p) > a.lateral_m:
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            if _lateral_reached(ro, mid, a, p) < a.lateral_m:
                lo = mid
            else:
                hi = mid
    _reverse(ro, hi, a, p)


def halt(ro, scene, a, p):
    ro.stop(decel=p.decel_mps2)


PRIMITIVE = Primitive(
    name="back",
    doc="stop, reverse while steering toward the chosen side, then stop",
    args=ARGS,
    params=PARAMS,
    edges=[
        Edge(START, stop, guard=room_behind),
        Edge(START, ABORT, note="no room behind"),
        Edge(stop, reverse_arc),
        Edge(reverse_arc, halt, guard=obstacle_near, interrupt=True),
        Edge(reverse_arc, halt),
        Edge(halt, EXIT),
    ],
)
