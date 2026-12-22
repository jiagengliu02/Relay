"""brake: come to rest as fast as the vehicle can, then stay stopped."""
from relay.library import EXIT, START, Arg, Edge, Primitive

ARGS = [
    Arg("hold_s", "s", range=(0.5, 1.5), envelope=(0.0, 5.0), default=1.0,
        doc="time to stay stopped after coming to rest"),
]

PARAMS = dict(
    decel_mps2=8.0,   # full braking
)


def stop(ro, scene, a, p):
    ro.stop(decel=p.decel_mps2)


def hold(ro, scene, a, p):
    ro.drive(0.0, duration=a.hold_s)


PRIMITIVE = Primitive(
    name="brake",
    doc="brake hard to a full stop and hold",
    args=ARGS,
    params=PARAMS,
    edges=[
        Edge(START, stop),
        Edge(stop, hold),
        Edge(hold, EXIT),
    ],
)
