"""Planned motion of the ego while a primitive is unrolled.

A step function receives a :class:`Rollout` positioned where the previous step
ended and appends motion to it with these verbs:

* ``drive``  : hold a wheel angle while the signed speed eases to a target;
* ``stop``   : brake to rest;
* ``follow`` : track a path such as a lane centerline;
* ``merge``  : move sideways onto a path and continue along it;
* ``shift``  : move sideways by a distance and end parallel (no path needed).

Motion is integrated at 20 Hz with a kinematic bicycle model under the
vehicle's limits and later sampled into 0.5 s plan rows.  A rollout can be
forked to try a motion without committing it (to size a wheel angle, measure
how far an acceleration carries, ...).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from relay.library.geometry import SMOOTHERSTEP_PEAK, Polyline, transition
from relay.library.scene import Lane, Limits

FINE_DT = 0.05
ROW_DT = 0.5
MAX_VERB_SEC = 30.0


@dataclass(frozen=True)
class Sample:
    t: float            # seconds since the primitive started
    x: float
    y: float
    heading: float      # from +y toward +x
    speed: float        # signed
    steer: float        # front-wheel angle, rad (+ = right)
    step: str


def _toward(value: float, target: float, max_change: float) -> float:
    return value + max(-max_change, min(max_change, target - value))


class Rollout:
    def __init__(self, limits: Limits, speed: float = 0.0, t: float = 0.0,
                 x: float = 0.0, y: float = 0.0, heading: float = 0.0) -> None:
        self.limits = limits
        self.x, self.y, self.heading = float(x), float(y), float(heading)
        self.speed = float(speed)
        self.steer = 0.0
        self.t = float(t)
        self.step = ""                 # set by the executor
        self.step_entered_t = float(t)  # when the current step was entered from another step
        self.samples: List[Sample] = []
        self._last_travel = 0.0        # path length covered by the most recent verb

    # ------------------------------------------------------------------ state
    @property
    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y])

    @property
    def time_in_step(self) -> float:
        return self.t - self.step_entered_t

    def station(self, lane: Lane) -> float:
        """Distance along the lane centerline of the point closest to the ego centre."""
        return lane.center.project(self.xy)[0]

    def offset(self, lane: Lane) -> float:
        """Signed lateral offset from the lane centerline (+ = right)."""
        return lane.center.project(self.xy)[1]

    def front_station(self, lane: Lane) -> float:
        """Station of the front bumper."""
        return self.station(lane) + 0.5 * self.limits.length_m

    def rear_station(self, lane: Lane) -> float:
        """Station of the rear bumper."""
        return self.station(lane) - 0.5 * self.limits.length_m

    def fork(self) -> "Rollout":
        """Independent copy at the same state, for trying a motion."""
        other = Rollout(self.limits, self.speed, self.t, self.x, self.y, self.heading)
        other.steer = self.steer
        other.step = self.step
        other.step_entered_t = self.step_entered_t
        return other

    # ------------------------------------------------------------------ verbs
    def drive(self, speed: float, steer_deg: float = 0.0, *, duration: Optional[float] = None,
              distance: Optional[float] = None, accel: Optional[float] = None,
              decel: Optional[float] = None) -> "Rollout":
        """Hold ``steer_deg`` while the signed speed eases toward ``speed``.

        Give exactly one of ``duration`` (s) or ``distance`` (m of travel).  A
        change of travel direction first brakes to rest.
        """
        if (duration is None) == (distance is None):
            raise ValueError("drive needs exactly one of duration / distance")
        cap = self.limits.max_steer_deg
        steer = math.radians(max(-cap, min(cap, float(steer_deg))))
        travelled, elapsed = 0.0, 0.0
        while elapsed < MAX_VERB_SEC:
            if duration is not None and elapsed >= duration - 1e-9:
                break
            if distance is not None and travelled >= distance - 1e-9:
                break
            v0 = self.speed
            v1 = self._ease(float(speed), accel, decel)
            v = 0.5 * (v0 + v1)
            self.heading += v / self.limits.wheelbase_m * math.tan(steer) * FINE_DT
            self.x += v * math.sin(self.heading) * FINE_DT
            self.y += v * math.cos(self.heading) * FINE_DT
            self.speed, self.steer = v1, steer
            travelled += abs(v) * FINE_DT
            elapsed += FINE_DT
            self._record()
            if distance is not None and abs(v1) < 1e-6 and abs(speed) < 1e-6:
                break  # cannot cover distance while commanded to rest
        self._last_travel = travelled
        return self

    def stop(self, decel: Optional[float] = None, hold: float = 0.0) -> "Rollout":
        """Brake straight to rest, then stay stopped for ``hold`` seconds."""
        decel = self.limits.decel_mps2 if decel is None else decel
        elapsed = 0.0
        while abs(self.speed) > 1e-6 and elapsed < MAX_VERB_SEC:
            self.drive(0.0, duration=FINE_DT, decel=decel)
            elapsed += FINE_DT
        if hold > 0.0:
            self.drive(0.0, duration=hold, decel=decel)
        return self

    def follow(self, path: Polyline, speed: float, *, duration: Optional[float] = None,
               distance: Optional[float] = None, accel: Optional[float] = None,
               decel: Optional[float] = None) -> "Rollout":
        """Track ``path`` forward from the closest point while easing to ``speed``.

        A car that is rolling backward is first braked to rest.
        """
        if (duration is None) == (distance is None):
            raise ValueError("follow needs exactly one of duration / distance")
        if speed < 0.0:
            raise ValueError("follow only moves forward; use drive to reverse")
        if self.speed < -1e-6:
            self.stop()                       # rolling backward: come to rest before following
        s, _ = path.project(self.xy)
        travelled, elapsed = 0.0, 0.0
        max_steer = math.radians(self.limits.max_steer_deg)
        while elapsed < MAX_VERB_SEC:
            if duration is not None and elapsed >= duration - 1e-9:
                break
            if distance is not None and travelled >= distance - 1e-9:
                break
            v0 = self.speed
            v1 = self._ease(min(float(speed), self._curve_speed(path, s)), accel, decel)
            ds = 0.5 * (v0 + v1) * FINE_DT
            s += ds
            p = path.point_at(s)
            new_heading = path.heading(s)
            steer = math.atan(self.limits.wheelbase_m * path.curvature(s))
            self.steer = max(-max_steer, min(max_steer, steer))
            self.x, self.y, self.heading, self.speed = p[0], p[1], new_heading, v1
            travelled += ds
            elapsed += FINE_DT
            self._record()
            if distance is not None and v1 < 1e-6 and speed < 1e-6:
                break
        self._last_travel = travelled
        return self

    def merge(self, dst: Polyline, speed: float, *, duration: float,
              accel: Optional[float] = None, decel: Optional[float] = None) -> "Rollout":
        """Move sideways onto ``dst`` and end travelling along it.

        ``duration`` is the time the sideways move should take.  The move is
        stretched when the wheel-angle limit would otherwise be exceeded, so the
        planned path is always one the vehicle can steer.
        """
        _s0, d0 = dst.project(self.xy)
        lim = self.limits
        # the path may not ask for more curvature than the wheels give, nor more
        # than the tyres give at the speed the car already has; while the car
        # speeds up along it, ``follow`` holds the speed to what the curve allows
        k_max = min(0.8 * math.tan(math.radians(lim.max_steer_deg)) / lim.wheelbase_m,
                    lim.lat_accel_mps2 / max(abs(self.speed), 0.1) ** 2)
        shortest = math.sqrt(SMOOTHERSTEP_PEAK * abs(d0) / k_max)
        length = max(self.reach(speed, duration, accel), shortest, 1.0)
        path, arc = transition(dst, self.xy, length)
        return self.follow(path, speed, distance=arc, accel=accel, decel=decel)

    def shift(self, lateral_m: float, *, speed: float, duration: float, split: float = 0.5,
              accel: Optional[float] = None) -> float:
        """Move sideways by ``lateral_m`` (+ = right) and end parallel to the current heading.

        The wheel is held to one side for ``split`` of ``duration`` and to the
        other side for the rest.  The second angle is chosen so the two heading
        changes cancel (heading change = distance / wheelbase * tan(angle)), and
        the first is searched so the net sideways motion matches the request.
        Returns the lateral shift achieved, which is smaller than requested when
        the wheel-angle limit is reached.
        """
        t_out = max(FINE_DT, duration * split)
        t_in = max(FINE_DT, duration - t_out)
        sign = 1.0 if lateral_m >= 0.0 else -1.0
        if speed < 0.0:
            sign = -sign                      # reversing: the same wheel angle moves the car the other way
        lim = self.limits
        v_peak = max(abs(self.speed), abs(speed), 0.1)
        cap = min(lim.max_steer_deg,
                  math.degrees(math.atan(lim.wheelbase_m * lim.hard_lat_accel_mps2 / v_peak ** 2)))
        h0 = self.heading
        normal = np.array([math.cos(h0), -math.sin(h0)])

        def run(ro: "Rollout", out_deg: float) -> float:
            start = ro.xy
            d_out = ro.drive(speed, sign * out_deg, duration=t_out, accel=accel)._last_travel
            d_in = ro.fork().drive(speed, 0.0, duration=t_in, accel=accel)._last_travel
            ratio = d_out / max(d_in, 1e-6)
            in_deg = math.degrees(math.atan(math.tan(math.radians(out_deg)) * ratio))
            ro.drive(speed, -sign * min(in_deg, cap), duration=t_in, accel=accel)
            return float((ro.xy - start) @ normal)

        want = abs(float(lateral_m))
        lo, hi = 0.0, cap
        if abs(run(self.fork(), cap)) <= want:
            lo = hi
        else:
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                if abs(run(self.fork(), mid)) < want:
                    lo = mid
                else:
                    hi = mid
        return run(self, 0.5 * (lo + hi))

    def reach(self, speed: float, duration: float, accel: Optional[float] = None) -> float:
        """Distance a straight run covers in ``duration`` while easing to ``speed`` (no commit)."""
        probe = self.fork()
        probe.heading = 0.0
        y0 = probe.y
        probe.drive(speed, duration=duration, accel=accel)
        return abs(probe.y - y0)

    def _curve_speed(self, path: Polyline, s: float) -> float:
        """Fastest speed the curvature just ahead on ``path`` allows."""
        lim = self.limits
        ahead = self.speed * self.speed / (2.0 * lim.decel_mps2) + 1.0
        k = max(abs(path.curvature(s + f * ahead)) for f in (0.0, 0.5, 1.0))
        return math.sqrt(lim.lat_accel_mps2 / k) if k > 1e-6 else math.inf

    # --------------------------------------------------------------- internals
    def _ease(self, target: float, accel: Optional[float], decel: Optional[float]) -> float:
        lim = self.limits
        v = self.speed
        decel = lim.decel_mps2 if decel is None else decel
        if v * target < -1e-9:                       # reversing direction: brake to rest first
            return _toward(v, 0.0, decel * FINE_DT)
        if abs(target) < abs(v):                     # slowing down
            return _toward(v, target, decel * FINE_DT)
        if accel is None:
            accel = lim.accel_mps2 if target >= 0.0 else lim.reverse_accel_mps2
        return _toward(v, target, accel * FINE_DT)

    def _record(self) -> None:
        self.t += FINE_DT
        self.samples.append(Sample(self.t, self.x, self.y, self.heading, self.speed, self.steer, self.step))

    def restore(self, sample: Sample) -> None:
        """Rewind the vehicle state to ``sample`` (used when a step is interrupted)."""
        self.t, self.x, self.y = sample.t, sample.x, sample.y
        self.heading, self.speed, self.steer = sample.heading, sample.speed, sample.steer
