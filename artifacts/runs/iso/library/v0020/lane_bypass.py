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
import math
from dataclasses import replace

import numpy as np

from relay.library import ABORT, EXIT, ROW_DT, START, Arg, Choice, Edge, Primitive, side_sign
from relay.library.geometry import box_corners, boxes_overlap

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
    regap_m=12.0,          # an obstruction farther ahead of the front than this is passed separately (iso v0007)
    passed_max_rel_deg=12.0,  # with nothing ahead, passed only when this close to along the lane (iso v0015)
    side_margin_m=0.4,     # sideways clearance to the obstruction while moving out
    lane_clearance_m=0.2,  # sideways clearance to anything standing along the borrowed lane
    front_margin_m=1.0,    # rear bumper this far past the obstruction before merging back
    retreat_after_s=4.0,   # stood this long for a car that stopped too: reverse into the own lane (iso v0004)
    retreat_look_m=30.0,
    retreat_crawl_mps=1.0,
    retreat_speed_mps=2.5,   # iso v0014: 1.5 -> 2.5, out of the oncoming lane sooner (lateral is per metre)
    retreat_s=5.0,
    retreat_clear_m=1.5,   # back out until the front is this far behind the obstruction (iso v0006)
    retreat_steer_deg=20.0,  # wheel angle of the straightening arc after the retreat (iso v0005)
    reverse_max_steer_deg=12.0,  # reversing, the controller holds the rack to 0.22 (~14 deg): plan within it (iso v0008)
    retreat_max_s=16.0,    # longest sideways part of the retreat (iso v0008)
    retreat_max_m=25.0,    # never reverse farther than this (iso v0008)
    entry_comfort_m=18.0,  # move out over this far when there is room (iso v0011)
    entry_room_margin_m=2.0,
    entry_max_s=5.0,
    poke_tol_m=0.4,        # waiting with the body this far into the borrowed lane, back out first (iso v0012)
    poke_settle_s=1.0,
    duck_room_m=8.0,       # this much room before the obstruction: duck back into the own lane on meeting (iso v0013)
    duck_stop_gap_m=1.0,
    settle_gap_m=3.0,      # settle stops this far short of a further obstruction (iso v0014)
    settle_decel_mps2=3.0,
    duck_min_decel_mps2=1.0,
    commit_m=6.0,          # this close to clearing the obstruction while moving, drive on rather than stop (iso v0009)
    commit_min_mps=2.0,
    retreat_margin_m=0.3,  # clearance of the reversing body to anything standing (iso v0008)
    meet_margin_s=0.5,     # spare time before oncoming traffic reaches the rest of the pass (iso v0002)
    meet_decel_mps2=6.0,   # braking when it would not (iso v0002)
    borrow_overlap_m=0.3,  # body this far over the own lane's edge still counts as using the borrowed lane (iso v0001)
    gap_margin_s=1.0,
    gap_confirm_s=1.0,
    phantom_range_m=80.0,  # an unseen oncoming car may stand this far ahead (iso v0017)
    phantom_min_mps=25.0,  # ... moving at least this fast (iso v0020: 1029 met a Charger at 20-25 m/s that was
                           # 120 m out, beyond the 100 m radar, when the car moved out; the scenes carry no speed limit)     # the gap must hold this long before moving out (iso v0016)      # spare time before traffic reaches the borrowed stretch
    max_wait_s=30.0,
    back_off_m=2.0,        # reverse this far when stopped too close to move out
    back_off_speed_mps=1.5,
    rear_gap_m=1.0,
    settle_s=1.0,          # straight travel in the own lane before handing back
    settle_max_s=6.0,      # keep settling until straight and centred, at most this long (iso v0005)
    settle_offset_m=0.3,
    settle_heading_deg=3.0,
    decel_mps2=4.0,
)


# ---------------------------------------------------------------- measurements
def _obstruction(ro, scene, p, within_m):
    """Static obstruction in the own lane from the rear bumper onward."""
    lane = scene.route_lane
    return scene.obstruction(lane, from_s=ro.rear_station(lane) - p.front_margin_m,
                             within_m=within_m, merge_gap_m=p.merge_gap_m)


def _move_out(ro, scene, a, p=None):
    """iso v0011: with room before the obstruction, spread the move out over up to entry_comfort_m.  From a
    stand, entry_s covers ~4 m and the 3 m sideways move swung the heading 30-45 degrees; interrupted there
    (meet_stop), the car stood pointing off the road (0015 under v0008, re-entering 20 m back after a retreat:
    it then drove off the carriageway and lost its lane)."""
    dur = a.entry_s
    if p is not None:
        span = _obstruction(ro, scene, p, p.look_ahead_m)
        room = (p.entry_comfort_m if span is None else
                min(p.entry_comfort_m, span.rear_s - ro.front_station(scene.route_lane) - p.entry_room_margin_m))
        while ro.reach(a.speed_mps, dur, a.accel_mps2) < room and dur < p.entry_max_s:
            dur += 0.25
    ro.merge(scene.lane(a.side).center, a.speed_mps, duration=dur, accel=a.accel_mps2)


def _merge_back(ro, scene, a):
    ro.merge(scene.route_lane.center, a.speed_mps, duration=a.return_s, accel=a.accel_mps2)


def _borrow(ro, scene, a, p, move_out=True):
    """Time the car needs the adjacent lane for, and the stretch of it that it uses."""
    lane = scene.lane(a.side)
    probe = ro.fork()
    s_lo = probe.rear_station(lane)
    if move_out:
        _move_out(probe, scene, a, p)
    while not passed(probe, scene, a, p) and probe.t - ro.t < 60.0:
        probe.follow(lane.center, a.speed_mps, duration=ROW_DT, accel=a.accel_mps2)
    s_hi = probe.front_station(lane)
    k = len(probe.samples)
    _merge_back(probe, scene, a)
    # iso v0001: the borrowed stretch ends where the body is out of the borrowed lane, not where the
    # merge-back curve ends (1021: at 10 m/s the merge runs ~20 m, onto a car parked in the oncoming
    # lane well past the obstruction, so the gap never opened and the primitive gave up)
    route, sign = scene.route_lane, side_sign(a.side)
    edge = 0.5 * route.width_m + p.borrow_overlap_m
    for smp in probe.samples[k:]:
        _, d = route.center.project((smp.x, smp.y))
        if sign * d + 0.5 * ro.limits.width_m <= edge:
            break
        s_hi = max(s_hi, lane.center.project((smp.x, smp.y))[0] + 0.5 * ro.limits.length_m)
    return probe.t - ro.t, s_lo, s_hi


def _in_own_lane(ro, scene):
    lane = scene.route_lane
    return abs(ro.offset(lane)) + 0.5 * ro.limits.width_m <= 0.5 * lane.width_m


def _same_way(lane, o):
    t = lane.center.tangent(lane.center.project((o.x, o.y))[0])
    return o.vx * t[0] + o.vy * t[1] >= 0.0


def _room_behind(ro, scene, p):
    # iso v0003: oncoming traffic does not take the room behind (0020: a car 72 m out on a bend, extrapolated
    # in a straight line, was put behind the car after two back-offs and the primitive gave up as boxed in)
    lane = scene.route_lane
    keep = []
    for o in scene.objects:
        if not o.static:
            t = lane.center.tangent(lane.center.project((o.x, o.y))[0])
            if o.vx * t[0] + o.vy * t[1] < 0.0:
                continue
        keep.append(o)
    scene = replace(scene, objects=tuple(keep))
    gap = scene.free_distance(ro.x, ro.y, ro.heading, backward=True) - 0.5 * ro.limits.length_m
    return gap > p.back_off_m + p.rear_gap_m


# ------------------------------------------------------------------------ guards
def blocked(ro, scene, a, p):
    """There is something to pass and a lane to pass it in."""
    lane = scene.lane(a.side)
    return (lane is not None and lane.drivable
            and _obstruction(ro, scene, p, p.look_ahead_m) is not None)


def _intrusion(ro, scene, a):
    """How far the body reaches past the own lane's edge toward the borrowed side (corners, so heading counts)."""
    lane, sign = scene.route_lane, side_sign(a.side)
    body = box_corners(ro.x, ro.y, ro.heading, ro.limits.length_m, ro.limits.width_m)
    return max(sign * lane.center.project(c)[1] for c in body) - 0.5 * lane.width_m


def poking_out(ro, scene, a, p):
    """iso v0012: waiting with the nose in the borrowed lane (1021 under v0008: give_way stopped the car 23 degrees
    askew, an oncoming car stopped 4.5 m from its nose to wait for it, and both stood until the 30 s limit).
    Back into the own lane, straight, before waiting on."""
    if ro.time_in_step < p.poke_settle_s or abs(ro.speed) > 0.3 or scene.lane(a.side) is None:
        return False
    if _intrusion(ro, scene, a) <= p.poke_tol_m:
        return False
    return _retreat_ok(ro, scene, a, p)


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
    _move_out(probe, scene, a, p)
    for smp in probe.samples:
        s, d = lane.center.project((smp.x, smp.y))
        if s + 0.5 * ro.limits.length_m >= span.rear_s:
            return sign * (d - edge) - 0.5 * ro.limits.width_m >= p.side_margin_m
    return True


def too_close(ro, scene, a, p):
    return not entry_clears(ro, scene, a, p) and _room_behind(ro, scene, p)


def boxed_in(ro, scene, a, p):
    return not entry_clears(ro, scene, a, p) and not _room_behind(ro, scene, p)


def gap_open(ro, scene, a, p, phantom=True):
    need_s, s_lo, s_hi = _borrow(ro, scene, a, p)
    corridor = 0.5 * ro.limits.width_m + p.lane_clearance_m
    lane = scene.lane(a.side)
    free_for = scene.time_until_occupied(lane, s_lo, s_hi, static_half_width_m=corridor)
    if phantom and lane.flow == "opposing":
        # iso v0017: the lane is known clear only as far as perception reaches.  Oncoming cars beyond about 70 m
        # are not seen (0020 under v0016: cars every ~95 m at 14 m/s, each first seen 50-60 m out), so an empty
        # reading said "free forever" and the car moved out into a stream it could never clear.  Assume one
        # unseen car at phantom_range_m, as fast as the fastest oncoming car seen (at least phantom_min_mps).
        v = max([p.phantom_min_mps] + [abs(o.speed) for o in scene.objects if not o.static and o.kind == "vehicle"])
        free_for = min(free_for, (ro.front_station(lane) + p.phantom_range_m - s_hi) / v)
    return free_for >= need_s + p.gap_margin_s


def gap_closed(ro, scene, a, p):
    return not gap_open(ro, scene, a, p)


def gap_confirmed(ro, scene, a, p):
    """iso v0016: the gap has held for gap_confirm_s.  Perception drops and finds oncoming cars from one replan
    to the next (0020 under v0013: free time inf, 0, inf, 1.5 s within 1.4 s); acting on the first open reading
    started 13 entries that were given up within 0.2-2 s, each leaving the car askew in the oncoming lane."""
    return ro.time_in_step >= p.gap_confirm_s and gap_open(ro, scene, a, p)


def ready(ro, scene, a, p):
    """Stand ready to move out while the gap is confirmed."""
    ro.stop(decel=p.decel_mps2)
    ro.drive(0.0, duration=ROW_DT)


def gap_lost(ro, scene, a, p):
    """Traffic will reach the borrowed stretch too early and the car can still stay in its lane."""
    # iso v0018: once moving out, only traffic actually seen counts: 1029 under v0017 saw the stretch grow from
    # 23.8 to 31.5 m a second after starting, the phantom car closed the gap, and it gave way five times
    return _in_own_lane(ro, scene) and not gap_open(ro, scene, a, p, phantom=False)


def duck_back(ro, scene, a, p):
    """iso v0013: oncoming traffic too close, and the car is still well short of the obstruction: steer back into
    the own lane and stop before the obstruction instead of standing in the oncoming lane (1015 under v0012:
    10 m short of the works when a Mercedes at 25 m/s came into view 50 m out; it stood in its lane, lost its lane
    reference, merged back across it and was hit)."""
    if not meet(ro, scene, a, p):
        return False
    span = _obstruction(ro, scene, p, p.look_ahead_m)
    if span is None or span.rear_s - ro.front_station(scene.route_lane) < p.duck_room_m:
        return False
    probe = ro.fork()
    duck(probe, scene, a, p)
    if probe.front_station(scene.route_lane) > span.rear_s - p.duck_stop_gap_m:
        return False
    if _intrusion(probe, scene, a) > p.poke_tol_m:
        return False
    grow = 2.0 * p.retreat_margin_m
    boxes = [o.corners() for o in scene.objects if o.static]
    for smp in probe.samples[::5]:
        body = box_corners(smp.x, smp.y, smp.heading, ro.limits.length_m + grow, ro.limits.width_m + grow)
        if any(boxes_overlap(body, c) for c in boxes):
            return False
    return True


def duck(ro, scene, a, p):
    """Steer back onto the own lane's centreline, braking to a stop duck_stop_gap_m short of the obstruction."""
    span = _obstruction(ro, scene, p, p.look_ahead_m)
    v = max(ro.speed, 0.1)
    if span is None:
        give_way(ro, scene, a, p)
        return
    room = max(span.rear_s - ro.front_station(scene.route_lane) - p.duck_stop_gap_m, 0.5)
    decel = min(max(v * v / (2.0 * room), p.duck_min_decel_mps2), p.decel_mps2)
    ro.merge(scene.route_lane.center, 0.0, duration=v / decel, decel=decel)
    ro.stop(decel=p.decel_mps2)


def _committed(ro, scene, p):
    """iso v0009: moving, and the rear bumper is within commit_m of clearing the obstruction: driving on and
    merging back leaves the oncoming lane sooner than stopping in it (1029 under v0006: 3.3 m short at 6.9 m/s,
    it braked to a stand beside the obstruction's end, merged back 1.7 s later and the Charger hit it)."""
    if ro.speed < p.commit_min_mps:
        return False
    span = _obstruction(ro, scene, p, p.look_ahead_m)
    if span is None:
        return True
    return span.front_s + p.front_margin_m - ro.rear_station(scene.route_lane) <= p.commit_m


def meet(ro, scene, a, p):
    """iso v0002: out of the own lane, oncoming traffic will reach the rest of the borrowed stretch before
    the car is back (0021: a car beyond the ~60 m sensing range when the pass began came into view at 60 m
    while the car was beside the obstruction; nothing checked it during pass_ and they collided)."""
    lane = scene.lane(a.side)
    if lane is None or _in_own_lane(ro, scene):
        return False
    if _committed(ro, scene, p):
        return False
    need_s, s_lo, s_hi = _borrow(ro, scene, a, p, move_out=False)
    corridor = 0.5 * ro.limits.width_m + p.lane_clearance_m
    free_for = scene.time_until_occupied(lane, s_lo, s_hi, static_half_width_m=corridor)
    return free_for < need_s + p.meet_margin_s


def already_out(ro, scene, a, p):
    """iso v0003: the car already stands in the borrowed lane, beside the obstruction (0012: handed over
    3 m left of the own lane's centre with the first barrier beside it; planning a move out from the own
    lane found it "too close to move out" and gave up)."""
    lane = scene.lane(a.side)
    if lane is None or not lane.drivable or _obstruction(ro, scene, p, p.look_ahead_m) is None:
        return False
    _, d_side = lane.center.project(ro.xy)
    _, d_own = scene.route_lane.center.project(ro.xy)
    return abs(d_side) < abs(d_own) and abs(d_side) <= 0.5 * lane.width_m


def _met_car_standing(ro, scene, a, p):
    """A car stands (or crawls) in the borrowed lane ahead, within `retreat_look_m` of the front."""
    lane = scene.lane(a.side)
    front = ro.front_station(lane)
    for o in scene.objects:
        if o.kind != "vehicle" or o.speed > p.retreat_crawl_mps:
            continue
        occ = scene.occupancy(lane, o)
        if occ is not None and 0.0 <= occ[0] - front <= p.retreat_look_m:
            return True
    return False


def stalemate(ro, scene, a, p):
    """iso v0004: stopped for oncoming traffic, it stopped too, and the car is still behind the obstruction
    (0021 under v0003: the Mustang stopped 9.7 m ahead and both stood for 2 minutes)."""
    if ro.time_in_step < p.retreat_after_s or not meet(ro, scene, a, p):
        return False
    if _obstruction(ro, scene, p, p.look_ahead_m) is None:
        return False                                  # nothing left to pass: met_passed merges back instead
    if not _met_car_standing(ro, scene, a, p):
        return False
    # iso v0005: the retreat (with its straightening arc) reverses up to ~10 m: that much room, not back_off's
    return _retreat_ok(ro, scene, a, p)


def _retreat_ok(ro, scene, a, p):
    probe = ro.fork()
    if not _plan_retreat(probe, scene, a, p):         # iso v0008: swept body checked against what stands
        return False
    need = float(np.hypot(probe.x - ro.x, probe.y - ro.y))
    keep = tuple(o for o in scene.objects if not o.static and _same_way(scene.route_lane, o))
    free = replace(scene, objects=keep).free_distance(ro.x, ro.y, ro.heading, backward=True)
    return free - 0.5 * ro.limits.length_m > need + p.rear_gap_m


def met_passed(ro, scene, a, p):
    """iso v0006: stopped for oncoming traffic with the obstruction already behind: merge back now (1015 under
    v0004: oncoming cars queued in front of the car, the obstruction was passed, and it stood for 2 minutes)."""
    return passed(ro, scene, a, p) and not _in_own_lane(ro, scene)


def meet_cleared(ro, scene, a, p):
    return not meet(ro, scene, a, p)


def passed(ro, scene, a, p):
    """Nothing left to pass: no obstruction close behind the rear bumper or ahead, short of one far enough
    ahead to merge back and settle before it.  iso v0007: v0000's test (nothing within merge_gap_m of the rear
    bumper) also held 13 m *before* the obstruction (0020 under v0005: enter was cut short by give_way, pass_
    found the obstruction just outside 12 m, merged back at once from 17 degrees askew and hit the fence)."""
    span = _obstruction(ro, scene, p, p.look_ahead_m)
    if span is None:
        # iso v0015: nothing ahead counts only when the car is roughly along its lane: 29 degrees askew in the
        # oncoming lane (0020 under v0012) the obstruction 20 m ahead fell outside the lane test, `passed` held,
        # and return_ drove into a standing Audi.  (Objects behind are not kept by perception, so "something was
        # passed" cannot be asked here.)
        lane = scene.route_lane
        s, _ = lane.center.project(ro.xy)
        tg = lane.center.tangent(s)
        rel = (ro.heading - math.atan2(tg[0], tg[1]) + math.pi) % (2.0 * math.pi) - math.pi
        return abs(math.degrees(rel)) <= p.passed_max_rel_deg
    if span.rear_s - ro.front_station(scene.route_lane) <= p.regap_m:
        return False
    # iso v0010: a far obstruction is a separate one only if one was just passed (1021); entering again from
    # 20 m back after a retreat (0020 under v0008) the obstruction ahead is the one still to pass.
    lane = scene.route_lane
    rear = ro.rear_station(lane)
    for o in scene.objects:
        if not o.static:
            continue
        occ = scene.occupancy(lane, o)
        if occ is not None and rear - p.merge_gap_m <= occ[1] <= ro.front_station(lane):
            return True
    return False


# ------------------------------------------------------------------------- steps
def wait(ro, scene, a, p):
    ro.stop(decel=p.decel_mps2)
    ro.drive(0.0, duration=ROW_DT)


def back_off(ro, scene, a, p):
    ro.drive(-p.back_off_speed_mps, distance=p.back_off_m)
    ro.stop(decel=p.decel_mps2)


def enter(ro, scene, a, p):
    _move_out(ro, scene, a, p)


def give_way(ro, scene, a, p):
    """Give the entry up: brake while steering back toward the own lane's centerline."""
    ro.merge(scene.route_lane.center, 0.0, duration=ro.speed / p.decel_mps2, decel=p.decel_mps2)
    ro.stop(decel=p.decel_mps2)


def pass_(ro, scene, a, p):
    ro.follow(scene.lane(a.side).center, a.speed_mps, duration=ROW_DT, accel=a.accel_mps2)


def meet_stop(ro, scene, a, p):
    """Stop where the car is, so oncoming traffic meets a standing car and can stop for it."""
    ro.stop(decel=p.meet_decel_mps2)
    ro.drive(0.0, duration=ROW_DT)


def _plan_retreat(ro, scene, a, p):
    """Plan the retreat into ``ro``; False (``ro`` untouched) when no reversing path clears what stands around.

    iso v0008: (1) reversing, the controller limits the rack to 0.22 (about 14 degrees of wheel), so the 30
    degree S-curve of v0005-v0007 was flown at half the curvature and the car stopped 0.7 m into the oncoming
    lane (0021: side-swiped by the Mustang it had yielded to); the whole retreat is now planned within
    reverse_max_steer_deg, and the sideways part is as long as that takes.  (2) The swept body is checked against
    everything standing; a hit sends the car straight back past that object before it turns in (0015, 0023: the
    trafficwarning trailer at the head of the works, in the own lane behind the car)."""
    route = scene.route_lane.center
    lim = replace(ro.limits, max_steer_deg=min(ro.limits.max_steer_deg, p.reverse_max_steer_deg))
    tan_cap = math.tan(math.radians(lim.max_steer_deg))
    statics = [o for o in scene.objects if o.static]
    span = _obstruction(ro, scene, p, p.look_ahead_m)
    front0 = ro.front_station(scene.route_lane)
    target = front0 if span is None else min(front0, span.rear_s - p.retreat_clear_m)

    def straighten(r):
        s, _ = route.project(r.xy)
        tng = route.tangent(s)
        delta = (math.atan2(tng[0], tng[1]) - r.heading + math.pi) % (2.0 * math.pi) - math.pi
        if abs(math.degrees(delta)) < 1.0:
            return
        dist = abs(delta) * r.limits.wheelbase_m / tan_cap
        r.drive(-p.retreat_speed_mps, -math.copysign(lim.max_steer_deg, delta), distance=dist)

    def build(r, over, straight_first):
        if over > 0.0:
            r.drive(-p.retreat_speed_mps, distance=over)
        if straight_first:
            straighten(r)               # iso v0012: from an askew stand, align first, then shift what is left
        right = np.array([math.cos(r.heading), -math.sin(r.heading)])
        s0, _ = route.project(r.xy)
        lateral = float((np.asarray(route.point_at(s0 - 6.0)) - r.xy) @ right)
        dur = 1.2 * math.sqrt(4.0 * lim.wheelbase_m * max(abs(lateral), 0.1) / tan_cap) / p.retreat_speed_mps
        dur = min(max(dur, p.retreat_s), p.retreat_max_s)
        for _ in range(8):
            f = r.fork()
            got = f.shift(-lateral, speed=-p.retreat_speed_mps, duration=dur)
            if abs(got) < abs(lateral) - 0.05 and dur < p.retreat_max_s:
                dur = min(1.25 * dur, p.retreat_max_s)   # the wheel limit was reached: take longer
                continue
            straighten(f)
            err = route.project(f.xy)[1]
            if abs(err) < 0.05:
                break
            lateral -= err
        if abs(lateral) > 0.05:
            r.shift(-lateral, speed=-p.retreat_speed_mps, duration=dur)
        straighten(r)
        r.stop(decel=p.decel_mps2)

    def first_hit(r):
        grow = 2.0 * p.retreat_margin_m
        here = box_corners(ro.x, ro.y, ro.heading, ro.limits.length_m + grow, ro.limits.width_m + grow)
        # what already touches the margin where the car stands (the met car, the obstruction alongside) is being
        # backed away from, not into
        boxes = [(o, c) for o, c in ((o, o.corners()) for o in statics) if not boxes_overlap(here, c)]
        for smp in r.samples[::5]:
            body = box_corners(smp.x, smp.y, smp.heading, r.limits.length_m + grow, r.limits.width_m + grow)
            for o, c in boxes:
                if boxes_overlap(body, c):
                    return o
        return None

    for _ in range(6):
        over = front0 - target
        if over > p.retreat_max_m:
            return False
        tries = []
        for straight_first in (False, True):
            r = ro.fork()
            r.limits = lim
            build(r, over, straight_first)
            if float(np.hypot(r.x - ro.x, r.y - ro.y)) > p.retreat_max_m + 5.0:
                continue
            tries.append((first_hit(r), len(r.samples), straight_first))
        if not tries:
            return False
        clean = [tr for tr in tries if tr[0] is None]
        if clean:
            _, _, straight_first = min(clean, key=lambda tr: tr[1])
            keep, ro.limits = ro.limits, lim
            try:
                build(ro, over, straight_first)
            finally:
                ro.limits = keep
            return True
        hit = tries[0][0]
        s_hit, _ = route.project((hit.x, hit.y))
        new_target = s_hit - 0.5 * max(hit.length_m, hit.width_m) - p.retreat_clear_m
        if new_target >= target - 0.5:
            return False                              # in the straight path itself: nothing to back past
        target = new_target
    return False


def retreat(ro, scene, a, p):
    """Reverse back into the own lane behind the obstruction and give the oncoming car its lane."""
    if not _plan_retreat(ro, scene, a, p):
        ro.stop(decel=p.decel_mps2)


def _lane_lost(ro, scene):
    """iso v0014: the bridge had no map lane and stood a straight lane on the car's own heading through it
    (0015 under v0008/v0012: off the carriageway on a bend; settle then drove straight on at 10 m/s into the
    verge).  Exactly zero offset and heading to the route lane, and no lane on either side, gives it away."""
    if scene.left is not None or scene.right is not None:
        return False
    lane = scene.route_lane
    s, d = lane.center.project(ro.xy)
    t = lane.center.tangent(s)
    rel = (ro.heading - math.atan2(t[0], t[1]) + math.pi) % (2.0 * math.pi) - math.pi
    return abs(d) < 1e-3 and abs(rel) < 1e-4


def _speed_for_room(ro, scene, a, p):
    """Speed from which the car still stops settle_gap_m short of the next obstruction in the own lane."""
    span = _obstruction(ro, scene, p, p.look_ahead_m)
    if span is None:
        return a.speed_mps
    room = span.rear_s - ro.front_station(scene.route_lane) - p.settle_gap_m
    # slowing from the present speed takes room too; then a settle_s step at v must still leave room to stop
    room -= max(ro.speed * ro.speed / (2.0 * p.decel_mps2) - 0.0, 0.0) * 0.5
    if room <= 0.0:
        return 0.0
    d, T = p.settle_decel_mps2, p.settle_s
    v = d * (-T + math.sqrt(T * T + 2.0 * room / d))
    return min(a.speed_mps, v)


def return_(ro, scene, a, p):
    if _lane_lost(ro, scene):
        ro.stop(decel=p.decel_mps2)
        return
    _merge_back(ro, scene, a)


def unsettled(ro, scene, a, p):
    """iso v0005: not yet straight in the own lane (0012 under v0003 ended 10 degrees off the lane with its
    tail in the next lane's space after a 1 s settle, and was side-swiped by a car from behind)."""
    if ro.time_in_step >= p.settle_max_s:
        return False
    lane = scene.route_lane
    s, d = lane.center.project(ro.xy)
    t = lane.center.tangent(s)
    rel = (ro.heading - math.atan2(t[0], t[1]) + math.pi) % (2.0 * math.pi) - math.pi
    return abs(d) > p.settle_offset_m or abs(math.degrees(rel)) > p.settle_heading_deg


def settle(ro, scene, a, p):
    """iso v0014: stop rather than drive on a lane made up from the car's heading, and keep the speed to what
    stops it before the next obstruction (1020 under v0012: settled at 10 m/s into a gnome 20 m on)."""
    if _lane_lost(ro, scene):
        ro.stop(decel=p.decel_mps2)
        ro.drive(0.0, duration=ROW_DT)
        return
    v = _speed_for_room(ro, scene, a, p)
    if v < 0.5:
        ro.stop(decel=p.decel_mps2)
        ro.drive(0.0, duration=ROW_DT)
        return
    ro.follow(scene.route_lane.center, v, duration=p.settle_s, accel=a.accel_mps2, decel=p.decel_mps2)


PRIMITIVE = Primitive(
    name="lane_bypass",
    doc="borrow the adjacent lane on the chosen side to pass a static obstruction, then return",
    args=ARGS,
    params=PARAMS,
    edges=[
        Edge(START, pass_, guard=already_out),
        Edge(START, wait, guard=blocked),
        Edge(START, ABORT, note="nothing to pass or no lane on that side"),

        Edge(wait, ABORT, guard=waited_too_long, note="no usable gap in the adjacent lane"),
        Edge(wait, back_off, guard=too_close),
        Edge(wait, ABORT, guard=boxed_in, note="too close to the obstruction to move out"),
        Edge(wait, ready, guard=gap_open),
        Edge(wait, retreat, guard=poking_out),
        Edge(wait, wait),

        Edge(ready, wait, guard=gap_closed),
        Edge(ready, enter, guard=gap_confirmed),
        Edge(ready, ready),
        Edge(back_off, wait),
        Edge(retreat, wait),

        Edge(enter, give_way, guard=gap_lost, interrupt=True),
        Edge(enter, duck, guard=duck_back, interrupt=True),
        Edge(enter, meet_stop, guard=meet, interrupt=True),
        Edge(enter, pass_),
        Edge(give_way, wait),
        Edge(duck, wait),

        Edge(pass_, duck, guard=duck_back, interrupt=True),
        Edge(pass_, meet_stop, guard=meet, interrupt=True),
        # pass_ runs one plan row, so its interrupt edges are never evaluated; check between rows (iso v0004)
        Edge(pass_, duck, guard=duck_back),
        Edge(pass_, meet_stop, guard=meet),
        Edge(pass_, return_, guard=passed),
        Edge(pass_, pass_),

        Edge(meet_stop, pass_, guard=meet_cleared),
        Edge(meet_stop, return_, guard=met_passed),
        Edge(meet_stop, retreat, guard=stalemate),
        Edge(meet_stop, meet_stop),

        Edge(return_, settle),
        Edge(settle, settle, guard=unsettled),
        Edge(settle, EXIT),
    ],
)
