"""Fit the proxy vehicle (``relay.sim.vehicle``) to CARLA logs of the evaluation run (``relay.paths.EVAL_RUN``).

Data: the evaluation's episodes give 20 Hz commands and speed, and 5 Hz world poses.
Split: the routes the evaluation completed are used for fitting; the failed
routes (the ones Relay repairs) are held out and the fit is scored on them.

* Steering (four numbers) is fitted on the yaw error of 3 s rollouts driven by
  the logged steer commands and the logged speed; the position of the logged
  point ahead of the rear axle is then fitted on the sideways position error.
* The speed response is learned from one-tick speed changes and scored by
  replaying the logged pedals for 1-3 s from the logged initial speed.

    python -m relay.sim.calibrate      # -> artifacts/proxy/{vehicle_params.json, speed_model.npz}
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import least_squares

from relay.sim.outcomes import load_outcomes
from relay.paths import ARTIFACTS, EVAL_ID, EVAL_RUN
from relay.sim.vehicle import (HISTORY, TICK, SpeedModel, VehicleParams, advance_pose,
                                 steer_update, yaw_rate)
from relay.sim.trace import load_episode, wrap

CACHE = ARTIFACTS / "cache" / "dynamics" / EVAL_ID
LAT_FIELDS = ["steer_tau_s", "steer_rate_dps", "steer_gain", "understeer"]
LAT_BOUNDS = ([0.01, 10.0, 0.3, 0.0], [1.0, 720.0, 2.0, 0.05])
HORIZONS = (20, 40, 60)          # ticks at which a speed replay is scored


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def episode_arrays(episode: str) -> Dict[str, np.ndarray]:
    """Cached per-episode arrays at 20 Hz plus the 5 Hz poses."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{episode}.npz"
    if path.exists():
        return dict(np.load(path))
    tr = load_episode(EVAL_RUN / "episodes" / episode, keep_plans="none")
    pf = tr.pose_frame.astype(np.int64)
    pose = tr.pose_xyyaw
    # the gear is not logged: reverse travel is displacement against the heading
    rev_pose = np.zeros(len(pf), dtype=bool)
    if len(pf) > 1:
        d = np.diff(pose[:, :2], axis=0)
        head = np.stack([np.cos(pose[:-1, 2]), np.sin(pose[:-1, 2])], axis=1)
        rev_pose[:-1] = (d * head).sum(axis=1) < -0.02
    reverse = np.zeros(len(tr.frame), dtype=bool)
    for k in np.flatnonzero(rev_pose):
        reverse[(tr.frame >= pf[k] - 4) & (tr.frame <= pf[min(k + 1, len(pf) - 1)] + 4)] = True
    maybe_reverse = reverse.copy()       # also every tick of a maneuver that can reverse
    for i, s in enumerate(tr.source):
        if any(tok in s for tok in ("back", "three_point")):
            maybe_reverse[i] = True
    arr = dict(frame=tr.frame, speed=tr.speed, thr=tr.throttle, brk=tr.brake, steer=tr.steer,
               reverse=maybe_reverse, moving_back=reverse, pose_frame=pf, pose=pose,
               pose_z=tr.pose_z, pose_pitch=tr.pose_pitch,
               recovery=np.array([s.startswith("recovery") for s in tr.source]))
    np.savez_compressed(path, **arr)
    return arr


def split_episodes() -> Tuple[List[str], List[str]]:
    outcomes = load_outcomes()
    fit = [o.episode for o in outcomes if o.success]
    test = [o.episode for o in outcomes if not o.success]
    return fit, test


def _contiguous(frame: np.ndarray, start: int, length: int) -> bool:
    return start + length < len(frame) and frame[start + length] - frame[start] == length


def _history(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    """``x`` at ticks ``k, k-1, ..., k-HISTORY+1`` as [len(k), HISTORY]."""
    return np.stack([x[k - j] for j in range(HISTORY)], axis=1)


def speed_samples(episodes: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """One-tick samples: features at tick k and the speed change to tick k + 1.

    Forward driving only.  Ticks of a maneuver that may reverse are left out
    because the gear is not logged; reverse ticks are added from the pose track
    where the car demonstrably moves backward.
    """
    X, Y = [], []
    for ep in episodes:
        a = episode_arrays(ep)
        f, v, n = a["frame"], a["speed"], len(a["frame"])
        k = np.arange(HISTORY, n - 1)
        k = k[f[k + 1] - f[k - HISTORY + 1] == HISTORY]
        back = a["moving_back"] if "moving_back" in a else np.zeros(n, dtype=bool)
        amb = a["reverse"] & ~back
        clean = np.ones(len(k), dtype=bool)
        for j in range(-1, HISTORY):
            clean &= ~amb[k - j]
        k = k[clean]
        is_back = back[k] & back[k + 1]
        mixed = back[k] != back[k + 1]
        k, is_back = k[~mixed], is_back[~mixed]
        X.append(SpeedModel.features(v[k], _history(a["thr"], k), _history(a["brk"], k), is_back))
        Y.append(v[k + 1] - v[k])
    return np.concatenate(X), np.concatenate(Y)


def speed_windows(episodes: List[str], length: int = max(HORIZONS), per_episode: int = 40, rng=None):
    """Forward-driving windows: speed [W, length+1], pedals [W, HISTORY-1+length], is-recovery [W]."""
    rng = rng or np.random.default_rng(7)
    rows = []
    for ep in episodes:
        a = episode_arrays(ep)
        f, v = a["frame"], a["speed"]
        ok = [s for s in range(HISTORY, len(f) - length - 1)
              if f[s + length] - f[s - HISTORY] == length + HISTORY
              and not a["reverse"][s - HISTORY: s + length + 1].any()
              and v[s: s + length].max() > 0.3]
        rec = [s for s in ok if a["recovery"][s: s + length].any()]
        nom = [s for s in ok if not a["recovery"][s: s + length].any()]
        for flag, pool in ((True, rec), (False, nom)):     # half from recovery maneuvers
            if pool:
                for s in rng.choice(pool, size=min(len(pool), per_episode // 2), replace=False):
                    rows.append((v[s: s + length + 1], a["thr"][s - HISTORY + 1: s + length],
                                 a["brk"][s - HISTORY + 1: s + length], flag))
    return tuple(np.stack([r[i] for r in rows]) for i in range(4))


def replay_speed(model: SpeedModel, v0: np.ndarray, thr: np.ndarray, brk: np.ndarray) -> np.ndarray:
    """Speed of forward rollouts driven by logged pedals; ``thr[:, HISTORY-1]`` is the first command."""
    steps = thr.shape[1] - HISTORY + 1
    cur = v0.copy()
    out = [cur]
    for t in range(steps):
        th = thr[:, t: t + HISTORY][:, ::-1]
        br = brk[:, t: t + HISTORY][:, ::-1]
        cur = np.maximum(0.0, cur + model.dv(cur, th, br, False))
        out.append(cur)
    return np.stack(out, axis=1)


def lat_windows(episodes: List[str], length: int = 60, warm: int = 20, per_episode: int = 30, rng=None):
    """Windows starting at a pose sample; yaw is compared at later pose samples."""
    rng = rng or np.random.default_rng(1)
    rows = []
    for ep in episodes:
        a = episode_arrays(ep)
        frame, pf, pose = a["frame"], a["pose_frame"], a["pose"]
        pos = {int(f): i for i, f in enumerate(frame)}
        cand_rec, cand_nom = [], []
        for k, f0 in enumerate(pf):
            i0 = pos.get(int(f0))
            if i0 is None or i0 < warm + 1 or not _contiguous(frame, i0 - warm - 1, warm + length + 1):
                continue
            sl = slice(i0 - warm - 1, i0 + length)
            if a["reverse"][sl].any() or a["speed"][i0: i0 + length].mean() < 1.5:
                continue
            if np.abs(a["steer"][sl]).max() < 0.02:
                continue
            (cand_rec if a["recovery"][sl].any() else cand_nom).append((k, i0))
        for pool in (cand_rec, cand_nom):
            if not pool:
                continue
            pick = rng.choice(len(pool), size=min(len(pool), per_episode // 2), replace=False)
            for j in pick:
                k, i0 = pool[j]
                f0 = pf[k]
                targets = [(int(pf[m] - f0), float(pose[m, 2]), pose[m, :2]) for m in range(k + 1, len(pf))
                           if 0 < pf[m] - f0 <= length]
                if len(targets) < 4:
                    continue
                rows.append(dict(
                    steer=a["steer"][i0 - warm - 1: i0 + length],
                    speed=a["speed"][i0: i0 + length + 1],
                    yaw0=float(pose[k, 2]),
                    xy0=pose[k, :2],
                    t_idx=np.array([t for t, _, _ in targets]),
                    yaw=np.array([y for _, y, _ in targets]),
                    xy=np.array([p for _, _, p in targets]),
                ))
    return rows


def replay_pose(p: VehicleParams, rows, warm: int = 20) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pose ``x, y, yaw`` [W, length+1] of rollouts driven by the logged steer commands and speed."""
    steer = np.stack([r["steer"] for r in rows])          # [W, warm+1+length]
    speed = np.stack([r["speed"] for r in rows])          # [W, length+1]
    delta = steer[:, 0] * math.radians(p.max_steer_deg)
    for t in range(1, warm + 1):                           # settle the rack before t0
        delta = steer_update(p, delta, steer[:, t])
    yaw = np.array([r["yaw0"] for r in rows])
    x = np.array([r["xy0"][0] for r in rows])
    y = np.array([r["xy0"][1] for r in rows])
    out = [(x, y, yaw)]
    for t in range(speed.shape[1] - 1):
        delta_n = steer_update(p, delta, steer[:, warm + 1 + t])
        v = 0.5 * (speed[:, t] + speed[:, t + 1])
        yaw_n = yaw + yaw_rate(p, v, 0.5 * (delta + delta_n)) * TICK
        x, y = advance_pose(p, x, y, yaw, yaw_n, v)
        yaw, delta = yaw_n, delta_n
        out.append((x, y, yaw))
    return tuple(np.stack([o[i] for o in out], axis=1) for i in range(3))


def _yaw_residual(p: VehicleParams, rows) -> np.ndarray:
    yaw = replay_pose(p, rows)[2]
    res = [wrap(yaw[i, r["t_idx"]] - r["yaw"]) for i, r in enumerate(rows)]
    return np.degrees(np.concatenate(res))


def _side_residual(p: VehicleParams, rows) -> np.ndarray:
    """Position error across the initial heading (m) at the pose samples."""
    x, y, _ = replay_pose(p, rows)
    res = []
    for i, r in enumerate(rows):
        dx, dy = x[i, r["t_idx"]] - r["xy"][:, 0], y[i, r["t_idx"]] - r["xy"][:, 1]
        res.append(-dx * math.sin(r["yaw0"]) + dy * math.cos(r["yaw0"]))
    return np.concatenate(res)


# ---------------------------------------------------------------------------
def fit_steering(base: VehicleParams, episodes: List[str]) -> Tuple[VehicleParams, int]:
    rows = lat_windows(episodes)
    x0 = [getattr(base, f) for f in LAT_FIELDS]
    res = least_squares(lambda x: _yaw_residual(replace(base, **dict(zip(LAT_FIELDS, x))), rows),
                        x0, bounds=LAT_BOUNDS, x_scale="jac")
    p = replace(base, **dict(zip(LAT_FIELDS, res.x)))
    # where on the body the logged position sits: only the sideways motion depends on it
    axle = least_squares(lambda x: _side_residual(replace(p, rear_axle_m=float(x[0])), rows),
                         [p.rear_axle_m], bounds=([0.0], [p.wheelbase_m]))
    return replace(p, rear_axle_m=float(axle.x[0])), len(rows)


def evaluate(p: VehicleParams, model: SpeedModel, episodes: List[str]) -> Dict[str, object]:
    v, thr, brk, is_rec = speed_windows(episodes)
    err = replay_speed(model, v[:, 0], thr, brk) - v
    travel = np.cumsum(err[:, 1:], axis=1) * TICK
    rows = lat_windows(episodes, rng=np.random.default_rng(8))
    yaw_err = np.abs(_yaw_residual(p, rows))
    side_err = np.abs(_side_residual(p, rows))
    report: Dict[str, object] = {"speed_windows": int(len(v)), "yaw_samples": int(len(yaw_err))}
    for h in HORIZONS:
        e = err[:, h]
        report[f"speed_{h * TICK:g}s"] = {
            "rmse": float(np.sqrt(np.mean(e ** 2))), "median_abs": float(np.median(np.abs(e))),
            "p90_abs": float(np.percentile(np.abs(e), 90)), "bias": float(e.mean()),
            "rmse_recovery": float(np.sqrt(np.mean(e[is_rec] ** 2))),
            "travel_median_abs_m": float(np.median(np.abs(travel[:, h - 1]))),
            "travel_p90_abs_m": float(np.percentile(np.abs(travel[:, h - 1]), 90)),
        }
    report["yaw_3s_deg"] = {"mean_abs": float(np.mean(yaw_err)), "p95_abs": float(np.percentile(yaw_err, 95))}
    report["sideways_3s_m"] = {"mean_abs": float(np.mean(side_err)), "p95_abs": float(np.percentile(side_err, 95))}
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ARTIFACTS / "proxy")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fit_eps, test_eps = split_episodes()

    params, n_lat = fit_steering(VehicleParams(), fit_eps)
    X, Y = speed_samples(fit_eps)
    model = SpeedModel.fit(X, Y)

    report = {
        "fit_routes": len(fit_eps), "held_out_routes": len(test_eps),
        "steering_windows": n_lat, "speed_samples": int(len(Y)),
        "reverse_speed_samples": int(X[:, 1].sum()),
        "on_fit_routes": evaluate(params, model, fit_eps[::3]),
        "on_held_out_routes": evaluate(params, model, test_eps),
    }
    params.save(args.out / "vehicle_params.json", report=report, source=str(EVAL_RUN))
    model.save(args.out / "speed_model.npz")
    print(json.dumps({"params": params.to_json(), **report}, indent=2))


if __name__ == "__main__":
    main()
