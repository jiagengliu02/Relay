"""CARLA-calibrated vehicle response for proxy rollouts (20 Hz).

A primitive's plan assumes the wheel angle and the speed change as commanded.
CARLA does not respond that way: the steering rack slews and lags, the launch
is delayed, the gearbox interrupts the drive while it shifts and the brakes
build up over several ticks.  This module maps the normalized
``VehicleControl`` (throttle, brake, steer, reverse) that System 0 commands on
each 0.05 s tick to the resulting ego motion.

* Lateral: a rate-limited first-order steering rack feeding a kinematic bicycle
  model whose rear axle rolls without sideslip (:class:`VehicleParams`, five
  fitted numbers).
* Longitudinal: a learned one-tick speed change given the current speed, the
  gear direction and the pedal commands of the last 0.4 s
  (:class:`SpeedModel`).  A closed-form pedal model cannot express the launch
  delay and the gear-shift gaps, which is why this part is learned.

Both parts are fitted to CARLA logs by ``relay.sim.calibrate``.

All state is batched: every field of :class:`VehicleState` has a leading
dimension ``N`` (one entry per parallel rollout).  World frame follows CARLA:
``yaw`` turns +x toward +y, positive steer turns right, i.e. increases yaw.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

TICK = 0.05
HISTORY = 8          # pedal commands the speed response depends on (ticks, most recent first)
AGAINST_GEAR_MPS = 0.05   # rolling against the selected gear faster than this: brake first


@dataclass
class VehicleParams:
    max_steer_deg: float = 70.0      # wheel lock reported by CARLA physics (Lincoln MKZ)
    wheelbase_m: float = 2.85
    steer_tau_s: float = 0.10        # first-order lag of the wheel angle
    steer_rate_dps: float = 120.0    # wheel-angle slew limit (deg/s)
    steer_gain: float = 1.0          # effective / commanded wheel angle
    understeer: float = 0.0          # yaw-rate attenuation 1 / (1 + K v^2)
    rear_axle_m: float = 1.4         # logged position (body centre) ahead of the rear axle

    def to_json(self) -> Dict[str, float]:
        return asdict(self)

    @classmethod
    def load(cls, path: Path) -> "VehicleParams":
        data = json.loads(Path(path).read_text())
        data = data.get("params", data)
        return cls(**{k: float(v) for k, v in data.items() if k in cls.__dataclass_fields__})

    def save(self, path: Path, **extra) -> None:
        Path(path).write_text(json.dumps({"params": self.to_json(), **extra}, indent=2))


def steer_update(p: VehicleParams, delta, steer, dt: float = TICK):
    """Wheel angle (rad) one tick after commanding normalized ``steer``."""
    cmd = np.clip(steer, -1.0, 1.0) * math.radians(p.max_steer_deg)
    want = (cmd - delta) * min(1.0, dt / max(p.steer_tau_s, 1e-3))
    limit = math.radians(p.steer_rate_dps) * dt
    return delta + np.clip(want, -limit, limit)


def yaw_rate(p: VehicleParams, v, delta):
    """Yaw rate (rad/s) at signed speed ``v`` with wheel angle ``delta``."""
    return v * np.tan(p.steer_gain * delta) / p.wheelbase_m / (1.0 + p.understeer * v * v)


def advance_pose(p: VehicleParams, x, y, yaw, yaw_n, v, dt: float = TICK):
    """Body-centre position after one tick.

    The point that rolls without sideslip is the rear axle, so that point is
    advanced along the heading and the body centre is carried ahead of it.
    """
    yaw_mid = 0.5 * (yaw + yaw_n)
    rx = x - p.rear_axle_m * np.cos(yaw) + v * np.cos(yaw_mid) * dt
    ry = y - p.rear_axle_m * np.sin(yaw) + v * np.sin(yaw_mid) * dt
    return rx + p.rear_axle_m * np.cos(yaw_n), ry + p.rear_axle_m * np.sin(yaw_n)


def _sequences(commands, n: int) -> np.ndarray:
    """``[T]`` or ``[N, T]`` commands as ``[N, T]``."""
    arr = np.asarray(commands, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    return np.broadcast_to(arr, (n, arr.shape[1]))


class SpeedModel:
    """One-tick change of the unsigned speed, learned from CARLA logs.

    A gradient-boosted tree ensemble, stored as plain arrays so that using it
    needs nothing beyond numpy (fitting needs scikit-learn).  Every tree's nodes
    sit in one flat table; a leaf points to itself, so walking ``depth`` levels
    from each root lands every sample on its leaf.
    """

    def __init__(self, feature, threshold, left, right, value, roots, baseline: float,
                 depth: int, history: int = HISTORY) -> None:
        self.feature = np.asarray(feature, dtype=np.int64)
        self.threshold = np.asarray(threshold, dtype=np.float64)
        self.left = np.asarray(left, dtype=np.int64)
        self.right = np.asarray(right, dtype=np.int64)
        self.value = np.asarray(value, dtype=np.float64)
        self.roots = np.asarray(roots, dtype=np.int64)
        self.baseline = float(baseline)
        self.depth = int(depth)
        self.history = int(history)

    @staticmethod
    def features(speed, thr_hist, brk_hist, reverse) -> np.ndarray:
        """``speed`` [N] unsigned; ``*_hist`` [N, H] most recent first; ``reverse`` [N] bool."""
        speed = np.asarray(speed, dtype=np.float64)
        rev = np.broadcast_to(np.asarray(reverse, dtype=np.float64), speed.shape)
        return np.concatenate([speed[:, None], rev[:, None], thr_hist, brk_hist], axis=1)

    @classmethod
    def fit(cls, features: np.ndarray, dv: np.ndarray, history: int = HISTORY) -> "SpeedModel":
        from sklearn.ensemble import HistGradientBoostingRegressor
        reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=31,
                                            min_samples_leaf=40, l2_regularization=1.0, random_state=0)
        reg.fit(features, dv)
        cols = {k: [] for k in ("feature", "threshold", "left", "right", "value")}
        roots, depth, offset = [], 0, 0
        for (tree,) in reg._predictors:
            nodes = tree.nodes
            own = offset + np.arange(len(nodes))
            leaf = nodes["is_leaf"].astype(bool)
            cols["feature"].append(np.where(leaf, 0, nodes["feature_idx"]))
            cols["threshold"].append(np.where(leaf, np.inf, nodes["num_threshold"]))
            cols["left"].append(np.where(leaf, own, offset + nodes["left"].astype(np.int64)))
            cols["right"].append(np.where(leaf, own, offset + nodes["right"].astype(np.int64)))
            cols["value"].append(np.where(leaf, nodes["value"], 0.0))
            roots.append(offset)
            depth = max(depth, int(nodes["depth"].max()))
            offset += len(nodes)
        model = cls(*(np.concatenate(cols[k]) for k in ("feature", "threshold", "left", "right", "value")),
                    roots, float(np.ravel(reg._baseline_prediction)[0]), depth, history)
        probe = features[:: max(1, len(features) // 2000)]
        if not np.allclose(model.predict(probe), reg.predict(probe), atol=1e-9):
            raise RuntimeError("exported speed model does not reproduce the fitted one")
        return model

    def predict(self, features: np.ndarray) -> np.ndarray:
        node = np.broadcast_to(self.roots, (len(features), len(self.roots)))
        for _ in range(self.depth):
            x = np.take_along_axis(features, self.feature[node], axis=1)
            node = np.where(x <= self.threshold[node], self.left[node], self.right[node])
        return self.baseline + self.value[node].sum(axis=1)

    def dv(self, speed, thr_hist, brk_hist, reverse) -> np.ndarray:
        return self.predict(self.features(speed, thr_hist, brk_hist, reverse))

    def save(self, path: Path) -> None:
        np.savez_compressed(path, feature=self.feature, threshold=self.threshold, left=self.left,
                            right=self.right, value=self.value, roots=self.roots,
                            baseline=self.baseline, depth=self.depth, history=self.history)

    @classmethod
    def load(cls, path: Path) -> "SpeedModel":
        d = np.load(path)
        return cls(d["feature"], d["threshold"], d["left"], d["right"], d["value"], d["roots"],
                   float(d["baseline"]), int(d["depth"]), int(d["history"]))


@dataclass
class VehicleState:
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray           # rad
    v: np.ndarray             # signed m/s (negative in reverse)
    delta: np.ndarray         # actual wheel angle, rad (+ = right)
    thr_hist: np.ndarray      # [N, HISTORY] commanded throttle, most recent first
    brk_hist: np.ndarray      # [N, HISTORY] commanded brake, most recent first

    @classmethod
    def at(cls, x=0.0, y=0.0, yaw=0.0, v=0.0, *, n: Optional[int] = None, delta=0.0,
           throttle=0.0, brake=0.0) -> "VehicleState":
        """State at a pose.  ``throttle`` / ``brake`` say what the pedals were doing just before:
        a scalar (held for the whole history) or ``[HISTORY]`` / ``[N, HISTORY]`` most recent first."""
        cols = np.broadcast_arrays(*(np.atleast_1d(np.asarray(c, dtype=np.float64))
                                     for c in (x, y, yaw, v, delta)))
        if n is None:
            n = len(cols[0])
        cols = [np.broadcast_to(c, (n,)).copy() for c in cols]

        def hist(value) -> np.ndarray:
            value = np.asarray(value, dtype=np.float64)
            if value.ndim == 0:
                return np.full((n, HISTORY), float(value))
            return np.broadcast_to(value, (n, HISTORY)).copy()

        return cls(*cols, hist(throttle), hist(brake))

    def copy(self) -> "VehicleState":
        return VehicleState(*(getattr(self, f).copy() for f in self.__dataclass_fields__))

    def __len__(self) -> int:
        return len(self.x)


class Vehicle:
    def __init__(self, params: VehicleParams, speed_model: SpeedModel) -> None:
        self.p = params
        self.speed_model = speed_model

    @classmethod
    def load(cls, directory: Path) -> "Vehicle":
        directory = Path(directory)
        return cls(VehicleParams.load(directory / "vehicle_params.json"),
                   SpeedModel.load(directory / "speed_model.npz"))

    def step(self, s: VehicleState, throttle, brake, steer, reverse=False,
             dt: float = TICK) -> VehicleState:
        """Apply one control tick to every rollout in ``s`` and return the new state."""
        n = len(s)
        throttle = np.broadcast_to(np.clip(np.asarray(throttle, dtype=np.float64), 0.0, 1.0), (n,))
        brake = np.broadcast_to(np.clip(np.asarray(brake, dtype=np.float64), 0.0, 1.0), (n,))
        reverse = np.broadcast_to(np.asarray(reverse, dtype=bool), (n,))

        thr_hist = np.concatenate([throttle[:, None], s.thr_hist[:, :-1]], axis=1)
        brk_hist = np.concatenate([brake[:, None], s.brk_hist[:, :-1]], axis=1)

        # a car still rolling against the selected gear is slowed by the throttle as by a brake;
        # below a crawl it counts as standing, so the gear can take over
        gear = np.where(reverse, -1.0, 1.0)
        against = s.v * gear < -AGAINST_GEAR_MPS
        speed = np.where(against | (s.v * gear >= 0.0), np.abs(s.v), 0.0)
        thr_in, brk_in, rev_in = thr_hist, brk_hist, reverse
        if against.any():
            thr_in = np.where(against[:, None], 0.0, thr_hist)
            brk_in = np.where(against[:, None], np.maximum(thr_hist, brk_hist), brk_hist)
            rev_in = np.where(against, ~reverse, reverse)
        speed_n = np.maximum(0.0, speed + self.speed_model.dv(speed, thr_in, brk_in, rev_in) * (dt / TICK))
        direction = np.where(against, -gear, gear)
        v_n = direction * speed_n

        delta_n = steer_update(self.p, s.delta, steer, dt)
        v_mid = 0.5 * (s.v + v_n)
        yaw_n = s.yaw + yaw_rate(self.p, v_mid, 0.5 * (s.delta + delta_n)) * dt
        x_n, y_n = advance_pose(self.p, s.x, s.y, s.yaw, yaw_n, v_mid, dt)
        return VehicleState(x_n, y_n, yaw_n, v_n, delta_n, thr_hist, brk_hist)

    def settle_steer(self, s: VehicleState, steer_commands) -> VehicleState:
        """Run the steering rack through earlier commands (``[T]`` or ``[N, T]``, oldest first)."""
        out = s.copy()
        cmds = _sequences(steer_commands, len(s))
        for t in range(cmds.shape[1]):
            out.delta = steer_update(self.p, out.delta, cmds[:, t])
        return out

    def replay(self, s0: VehicleState, throttle, brake, steer, reverse=False) -> Dict[str, np.ndarray]:
        """Open-loop rollout of command sequences ``[T]`` or ``[N, T]``.

        Returns ``x, y, yaw, v, delta`` as ``[N, T + 1]`` (index 0 is ``s0``).
        """
        n = len(s0)
        seq = [_sequences(c, n) for c in (throttle, brake, steer)]
        steps = seq[0].shape[1]
        rev = np.broadcast_to(np.atleast_2d(np.asarray(reverse, dtype=bool)), (n, steps))
        s = s0
        out = {k: [getattr(s, k)] for k in ("x", "y", "yaw", "v", "delta")}
        for t in range(steps):
            s = self.step(s, seq[0][:, t], seq[1][:, t], seq[2][:, t], rev[:, t])
            for k in out:
                out[k].append(getattr(s, k))
        return {k: np.stack(v, axis=1) for k, v in out.items()}
