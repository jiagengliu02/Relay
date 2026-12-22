"""three_point: turn the car around in three legs (forward, reverse, forward).

Each leg turns the heading by the same share of `turn_deg`.  The first leg
swings toward `side`.
"""
import math

from relay.library import EXIT, START, Arg, Choice, Edge, Primitive, side_sign

ARGS = [
    Choice("side", options=("left", "right"), default="left",
           doc="side the first forward leg swings toward"),
    Arg("turn_deg", "deg", range=(180.0, 180.0), envelope=(90.0, 180.0), default=180.0,
        doc="total change of heading"),
]

PARAMS = dict(
    steer_deg=30.0,
    forward_speed_mps=3.0,
    reverse_speed_mps=2.0,
    decel_mps2=8.0,
)


def _leg_m(ro, a, p):
    """Arc length that turns the heading by one third of the total."""
    leg = math.radians(a.turn_deg) / 3.0
    return leg * ro.limits.wheelbase_m / math.tan(math.radians(p.steer_deg))


def swing_out(ro, scene, a, p):
    ro.drive(p.forward_speed_mps, side_sign(a.side) * p.steer_deg, distance=_leg_m(ro, a, p))
    ro.stop(decel=p.decel_mps2)


def swing_back(ro, scene, a, p):
    ro.drive(-p.reverse_speed_mps, -side_sign(a.side) * p.steer_deg, distance=_leg_m(ro, a, p))
    ro.stop(decel=p.decel_mps2)


def swing_through(ro, scene, a, p):
    ro.drive(p.forward_speed_mps, side_sign(a.side) * p.steer_deg, distance=_leg_m(ro, a, p))


def straighten(ro, scene, a, p):
    ro.stop(decel=p.decel_mps2)


PRIMITIVE = Primitive(
    name="three_point",
    doc="turn around with a three-point turn",
    args=ARGS,
    params=PARAMS,
    edges=[
        Edge(START, swing_out),
        Edge(swing_out, swing_back),
        Edge(swing_back, swing_through),
        Edge(swing_through, straighten),
        Edge(straighten, EXIT),
    ],
)
