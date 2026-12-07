"""System 0 as it tracks a committed recovery plan.

A port of the harness controller (``adapters/carla_agent/control/sparsedrivev2_pid.py``
in the AgenticDriving tree), restricted to what it does while a primitive is
held: decode the current phase of the plan from its signed speed rows, run the
SparseDriveV2 PID on that phase, and blend the feedback steer with the plan's
own wheel angle.  Gains, clamps and the order of the post-processing steps are
the production ones; ``tests/test_system0.py`` replays logged frames to check it.

Left out, on purpose:

* the gains and steer bounds that the production file keys on the *names*
  ``lane_bypass_left`` / ``lane_bypass_right``.  They compensate for the shape
  of the old hand-written bypass and do not apply to the rewritten library;
* the pedestrian and vehicle speed caps, which read perception output and act
  as a separate safety layer below the primitive.

Frames: waypoints are ego-local ``[x_right, y_forward]``; state rows are
``(signed speed m/s, front-wheel angle rad)``, one per 0.5 s plan row.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np


class WindowPID:
    """The SparseDriveV2 PID: the integral is the mean of the last ``n`` errors."""

    def __init__(self, kp: float, ki: float, kd: float, n: int) -> None:
        self.kp, self.ki, self.kd = kp, ki, kd
        self.window = deque([0.0] * n, maxlen=n)

    def step(self, error: float) -> float:
        self.window.append(float(error))
        integral = float(np.mean(self.window))
        derivative = self.window[-1] - self.window[-2]
        return self.kp * error + self.ki * integral + self.kd * derivative


@dataclass(frozen=True)
class System0Config:
    turn_kp: float = 1.0
    turn_ki: float = 0.75
    turn_kd: float = 0.4
    turn_n: int = 10
    speed_kp: float = 5.0
    speed_ki: float = 0.5
    speed_kd: float = 1.0
    speed_n: int = 10
    aim_gain: float = 0.5            # aim distance = aim_gain * speed + aim_offset, clipped
    aim_offset_m: float = 2.5
    min_aim_m: float = 4.0
    max_aim_m: float = 8.0
    max_throttle: float = 1.0
    brake_speed: float = 0.2         # a target below this is a stop
    brake_ratio: float = 1.1         # brake when speed / target exceeds this
    clip_delta: float = 1.0
    feedforward_weight: float = 0.9
    conflict_error: float = 0.08     # normalized heading error above which feedback may override


@dataclass(frozen=True)
class Control:
    throttle: float
    brake: float
    steer: float                     # normalized, + = right
    reverse: bool
    target_speed: float = 0.0
    angle: float = 0.0               # normalized heading error to the aim point


def heading_error(aim) -> float:
    """Signed heading error to an aim point, normalized so a quarter turn is 1."""
    return float(np.clip(math.atan2(float(aim[0]), float(aim[1])) / (math.pi / 2.0), -1.0, 1.0))


class System0:
    def __init__(self, max_steer_deg: float = 70.0, config: Optional[System0Config] = None) -> None:
        self.cfg = config or System0Config()
        self.max_steer_rad = math.radians(max_steer_deg)
        self.reset()

    def reset(self) -> None:
        c = self.cfg
        self.turn = WindowPID(c.turn_kp, c.turn_ki, c.turn_kd, c.turn_n)
        self.speed = WindowPID(c.speed_kp, c.speed_ki, c.speed_kd, c.speed_n)

    # -- the SparseDriveV2 control law ------------------------------------------------
    def pid(self, waypoints: np.ndarray, target_speed: float, speed: float, *,
            steer_while_braking: bool = False):
        """Returns ``(steer, throttle, brake: bool, angle)`` for forward-pointing waypoints."""
        c = self.cfg
        brake = target_speed < c.brake_speed or speed / target_speed > c.brake_ratio
        throttle = self.speed.step(float(np.clip(target_speed - speed, 0.0, c.clip_delta)))
        throttle = 0.0 if brake else float(np.clip(throttle, 0.0, c.max_throttle))

        aim_dist = float(np.clip(c.aim_gain * speed + c.aim_offset_m, c.min_aim_m, c.max_aim_m))
        norms = np.linalg.norm(waypoints[:-1], axis=1)
        angle = heading_error(waypoints[int(np.abs(norms - aim_dist).argmin())])
        if speed < 0.01:
            angle = 0.0              # standing still: do not let the error build up in the integral
        if brake and not (steer_while_braking and target_speed >= c.brake_speed):
            angle = 0.0
        steer = float(np.clip(self.turn.step(angle), -1.0, 1.0))
        return steer, throttle, brake, angle

    # -- tracking a held primitive ------------------------------------------------------
    def track(self, waypoints, states, speed: float, *, feedback_override: bool = False) -> Control:
        """One 20 Hz control tick.

        ``waypoints`` [K, 2] are the plan rows still ahead, in the current ego
        frame, and ``states`` [K, 2] the matching state rows (K >= 2).
        ``feedback_override`` lets the feedback steer replace the plan's wheel
        angle when the two disagree in sign (production enables it for
        ``back_bypass`` only).
        """
        c = self.cfg
        points = np.asarray(waypoints, dtype=np.float64).reshape(-1, 2)
        rows = np.asarray(states, dtype=np.float64).reshape(-1, 2)
        speed = abs(float(speed))

        signed = float(rows[0, 0])
        reverse = signed < -1e-4
        target = abs(signed)
        sign = -1 if reverse else (1 if signed > 1e-4 else 0)
        # rows of the current phase: until the direction of travel changes
        phase = 1
        if sign != 0:
            limit = min(len(rows), len(points))
            while phase < limit:
                nxt = float(rows[phase, 0])
                if (-1 if nxt < -1e-4 else (1 if nxt > 1e-4 else 0)) != sign:
                    break
                phase += 1
        # the aim search skips the last waypoint, so keep the boundary pose plus one beyond it
        points = points[: min(len(points), max(2, phase + 2))]
        steer_while_braking = bool(sign != 0 and np.max(np.abs(rows[: max(phase, 1), 1])) > 1e-4)
        feedforward = float(np.clip(rows[0, 1] / self.max_steer_rad, -1.0, 1.0))

        steer, throttle, braking, angle = self.pid(-points if reverse else points, target, speed,
                                                   steer_while_braking=steer_while_braking)
        brake = 1.0 if braking else 0.0
        if target > c.brake_speed and braking:
            # a plan row is an exact next speed: brake in proportion to the overspeed
            brake = float(np.clip(max(speed - target, 0.0) / 2.0, 0.0, 1.0))
        if brake < 0.05:
            brake = 0.0
        if throttle > brake:
            brake = 0.0
        if reverse:
            steer = -steer
        if abs(feedforward) > 1e-4:
            conflict = steer * feedforward < 0.0
            if not (feedback_override and conflict and abs(angle) >= c.conflict_error):
                steer = float(np.clip((1.0 - c.feedforward_weight) * steer
                                      + c.feedforward_weight * feedforward, -1.0, 1.0))
        return Control(float(np.clip(throttle, 0.0, 1.0)), float(np.clip(brake, 0.0, 1.0)),
                       float(np.clip(steer, -1.0, 1.0)), reverse, target, angle)
