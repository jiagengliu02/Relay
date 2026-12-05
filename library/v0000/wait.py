"""wait: ease to rest and remain stopped (let the scene resolve itself)."""
from relay.library import EXIT, START, Arg, Edge, Primitive

ARGS = [
    Arg("duration_s", "s", range=(0.5, 2.0), envelope=(0.5, 10.0), default=1.0,
        doc="time to remain stopped"),
]

PARAMS = dict(
    decel_mps2=4.0,   # comfortable braking if the vehicle is still rolling
)


def settle(ro, scene, a, p):
    ro.stop(decel=p.decel_mps2)


def hold(ro, scene, a, p):
    ro.drive(0.0, duration=a.duration_s)


PRIMITIVE = Primitive(
    name="wait",
    doc="remain stopped and wait",
    args=ARGS,
    params=PARAMS,
    edges=[
        Edge(START, settle),
        Edge(settle, hold),
        Edge(hold, EXIT),
    ],
)
