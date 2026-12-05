"""lane_bypass: borrow the adjacent lane to pass an obstruction, then return.

    START -> wait -> enter -> pass_ -> return_ -> settle -> EXIT
               |  ^     |
               v  |     v (gap lost before the car has left its lane)
            back_off   give_way -> wait

The car waits stopped until the borrowed stretch is free for long enough,
moves onto the adjacent lane's centerline, follows it until its rear bumper is
past the obstruction, and merges back.  The adjacent lane may carry traffic in
either direction.
"""
from relay.library import ABORT, EXIT, ROW_DT, START, Arg, Choice, Edge, Primitive, side_sign

ARGS = [
    Choice("side", options=("left", "right"), doc="side of the lane to borrow"),
    Arg("speed_mps", "m/s", range=(6.0, 12.0), envelope=(3.0, 15.0), default=10.0,
        doc="speed to reach while passing"),
    Arg("accel_mps2", "m/s^2", range=(2.5, 3.5), envelope=(1.0, 4.5), default=3.5,
        doc="acceleration out of the stop"),
    Arg("entry_s", "s", range=(1.0, 2.0), envelope=(0.8, 4.0), default=1.5,
        doc="time taken to move onto the adjacent lane"),
    Arg("return_s", "s", range=(1.0, 1.5), envelope=(0.8, 4.0), default=1.0,
        doc="time taken to merge back"),
]

PARAMS = dict(
    look_ahead_m=40.0,     # an obstruction farther than this is not this primitive's business
    merge_gap_m=12.0,      # obstacles closer together than this are passed in one go
    side_margin_m=0.4,     # sideways clearance to the obstruction while moving out
    lane_clearance_m=0.2,  # sideways clearance to anything standing along the borrowed lane
    front_margin_m=1.0,    # rear bumper this far past the obstruction before merging back
    gap_margin_s=1.0,      # spare time before traffic reaches the borrowed stretch
    max_wait_s=30.0,
    back_off_m=2.0,        # reverse this far when stopped too close to move out
    back_off_speed_mps=1.5,
    rear_gap_m=1.0,
    settle_s=1.0,          # straight travel in the own lane before handing back
    decel_mps2=4.0,
)


# ---------------------------------------------------------------- measurements
def _obstruction(ro, scene, p, within_m):
    """Static obstruction in the own lane from the rear bumper onward."""
    lane = scene.route_lane
    return scene.obstruction(lane, from_s=ro.rear_station(lane) - p.front_margin_m,
                             within_m=within_m, merge_gap_m=p.merge_gap_m)


def _move_out(ro, scene, a):
    ro.merge(scene.lane(a.side).center, a.speed_mps, duration=a.entry_s, accel=a.accel_mps2)


def _merge_back(ro, scene, a):
    ro.merge(scene.route_lane.center, a.speed_mps, duration=a.return_s, accel=a.accel_mps2)


def _borrow(ro, scene, a, p):
    """Time the car needs the adjacent lane for, and the stretch of it that it uses."""
    lane = scene.lane(a.side)
    probe = ro.fork()
    s_lo = probe.rear_station(lane)
    _move_out(probe, scene, a)
    while not passed(probe, scene, a, p) and probe.t - ro.t < 60.0:
        probe.follow(lane.center, a.speed_mps, duration=ROW_DT, accel=a.accel_mps2)
    s_hi = probe.front_station(lane)
    _merge_back(probe, scene, a)
    return probe.t - ro.t, s_lo, max(s_hi, probe.front_station(lane))


def _in_own_lane(ro, scene):
    lane = scene.route_lane
    return abs(ro.offset(lane)) + 0.5 * ro.limits.width_m <= 0.5 * lane.width_m


def _room_behind(ro, scene, p):
    gap = scene.free_distance(ro.x, ro.y, ro.heading, backward=True) - 0.5 * ro.limits.length_m
    return gap > p.back_off_m + p.rear_gap_m


# ------------------------------------------------------------------------ guards
def blocked(ro, scene, a, p):
    """There is something to pass and a lane to pass it in."""
    lane = scene.lane(a.side)
    return (lane is not None and lane.drivable
            and _obstruction(ro, scene, p, p.look_ahead_m) is not None)


def waited_too_long(ro, scene, a, p):
    return ro.time_in_step > p.max_wait_s


def entry_clears(ro, scene, a, p):
    """Moving out from here keeps `side_margin_m` to the obstruction's near edge."""
    span = _obstruction(ro, scene, p, p.look_ahead_m)
    if span is None:
        return True
    lane, sign = scene.route_lane, side_sign(a.side)
    offsets = [lane.center.project(c)[1] for o in span.objects for c in o.corners()]
    edge = min(offsets) if sign < 0 else max(offsets)
    probe = ro.fork()
    _move_out(probe, scene, a)
    for smp in probe.samples:
        s, d = lane.center.project((smp.x, smp.y))
        if s + 0.5 * ro.limits.length_m >= span.rear_s:
            return sign * (d - edge) - 0.5 * ro.limits.width_m >= p.side_margin_m
    return True


def too_close(ro, scene, a, p):
    return not entry_clears(ro, scene, a, p) and _room_behind(ro, scene, p)


def boxed_in(ro, scene, a, p):
    return not entry_clears(ro, scene, a, p) and not _room_behind(ro, scene, p)


def gap_open(ro, scene, a, p):
    need_s, s_lo, s_hi = _borrow(ro, scene, a, p)
    corridor = 0.5 * ro.limits.width_m + p.lane_clearance_m
    free_for = scene.time_until_occupied(scene.lane(a.side), s_lo, s_hi, static_half_width_m=corridor)
    return free_for >= need_s + p.gap_margin_s


def gap_lost(ro, scene, a, p):
    """Traffic will reach the borrowed stretch too early and the car can still stay in its lane."""
    return _in_own_lane(ro, scene) and not gap_open(ro, scene, a, p)


def passed(ro, scene, a, p):
    return _obstruction(ro, scene, p, p.merge_gap_m) is None


# ------------------------------------------------------------------------- steps
def wait(ro, scene, a, p):
    ro.stop(decel=p.decel_mps2)
    ro.drive(0.0, duration=ROW_DT)


def back_off(ro, scene, a, p):
    ro.drive(-p.back_off_speed_mps, distance=p.back_off_m)
    ro.stop(decel=p.decel_mps2)


def enter(ro, scene, a, p):
    _move_out(ro, scene, a)


def give_way(ro, scene, a, p):
    """Give the entry up: brake while steering back toward the own lane's centerline."""
    ro.merge(scene.route_lane.center, 0.0, duration=ro.speed / p.decel_mps2, decel=p.decel_mps2)
    ro.stop(decel=p.decel_mps2)


def pass_(ro, scene, a, p):
    ro.follow(scene.lane(a.side).center, a.speed_mps, duration=ROW_DT, accel=a.accel_mps2)


def return_(ro, scene, a, p):
    _merge_back(ro, scene, a)


def settle(ro, scene, a, p):
    ro.follow(scene.route_lane.center, a.speed_mps, duration=p.settle_s, accel=a.accel_mps2)


PRIMITIVE = Primitive(
    name="lane_bypass",
    doc="borrow the adjacent lane on the chosen side to pass a static obstruction, then return",
    args=ARGS,
    params=PARAMS,
    edges=[
        Edge(START, wait, guard=blocked),
        Edge(START, ABORT, note="nothing to pass or no lane on that side"),

        Edge(wait, ABORT, guard=waited_too_long, note="no usable gap in the adjacent lane"),
        Edge(wait, back_off, guard=too_close),
        Edge(wait, ABORT, guard=boxed_in, note="too close to the obstruction to move out"),
        Edge(wait, enter, guard=gap_open),
        Edge(wait, wait),

        Edge(back_off, wait),

        Edge(enter, give_way, guard=gap_lost, interrupt=True),
        Edge(enter, pass_),
        Edge(give_way, wait),

        Edge(pass_, return_, guard=passed),
        Edge(pass_, pass_),

        Edge(return_, settle),
        Edge(settle, EXIT),
    ],
)
