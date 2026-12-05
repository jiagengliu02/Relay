"""Go / no-go check of the proxy vehicle on the scripted Route 21 runs.

The runs (``relay_example/staged``) execute ``lane_bypass`` open loop in CARLA
with a counter-steer of 0.5 s or 1.0 s.  With 0.5 s the car leaves the road and
the guard aborts; with 1.0 s it completes.  None of this data was used for
calibration, and its controller (wheel angle held per plan row, P speed loop)
differs from the one that produced the calibration logs.

Three rollouts are compared with CARLA per run, over the primitive (up to the
guard abort or the hand-back; after the abort the CARLA car hits roadside
geometry, which is the scene's business and not the vehicle's):

* steering : logged steer commands and logged speed.  Tests the steering rack
             and the bicycle model alone.
* replay   : logged throttle, brake and steer.  Adds the speed response.  The
             staged agent holds its speed with a steady partial throttle, where
             the learned speed response runs up to 2 m/s fast (the gear, which
             sets how much a given throttle accelerates, is not logged).
             Reported, not part of the decision.
* predict  : only the plan rows and the state at the start of the primitive,
             with the staged controller closed around the proxy.  This is how
             range evolution uses the proxy.

Go requires that ``predict`` gives the CARLA outcome (abort at the same plan
row, or completion) with the peak heading and the lateral position within the
thresholds below.  The two open-loop replays are diagnostics: their error
grows with the length of the run because nothing corrects it.

    python -m relay.sim.validate      # -> artifacts/proxy/route21.{json,png}
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np

from relay.paths import ARTIFACTS, STAGED_RUNS
from relay.sim.vehicle import (HISTORY, TICK, Vehicle, VehicleState, advance_pose, steer_update,
                                 yaw_rate)

ROW_TICKS = 10                   # one plan row = 0.5 s
GUARD_TICKS = 2                  # ticks off the carriageway before the guard aborts
# thresholds of the go / no-go decision
MAX_HEADING_ERR_DEG = 3.0        # predicted vs CARLA peak heading relative to the lane
MAX_LATERAL_ERR_M = 0.5          # predicted vs CARLA lateral position, worst tick


def _wrap_deg(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def load_run(run_dir: Path) -> Dict[str, object]:
    ticks = [json.loads(line) for line in open(run_dir / "tick.jsonl")]
    events = {e["event"]: (t["n"], e) for t in ticks for e in t["events"]}
    col = lambda k: np.array([t[k] for t in ticks], dtype=np.float64)   # noqa: E731
    n0 = events["primitive_start"][0]
    rows = events["rollout"][1]["rows"]
    lane_yaw = _wrap_deg(col("yaw") - col("heading_err"))
    return dict(
        name=run_dir.name, n0=n0, rows=rows, lane_width=events["init"][1]["lane_width"],
        counter_steer=events["init"][1]["counter_steer_sec"],
        aborted_row=events["guard_abort"][1]["row"] if "guard_abort" in events else None,
        state=[t["state"] for t in ticks],
        x=col("x"), y=col("y"), yaw=np.radians(col("yaw")), speed=col("speed"),
        thr=col("thr"), brk=col("brk"), steer=col("steer"),
        lateral=col("lateral"), heading_err=col("heading_err"),
        lane_yaw=math.radians(float(lane_yaw[n0])),
    )


def lane_frame(run, x, y, yaw):
    """Lateral offset (m, + = right) and heading (deg) relative to the lane at the primitive start.

    The lane is straight over the maneuver, so one frame serves the whole run.
    """
    n0, ly = run["n0"], run["lane_yaw"]
    right = np.array([-math.sin(ly), math.cos(ly)])
    lateral = run["lateral"][n0] + (x - run["x"][n0]) * right[0] + (y - run["y"][n0]) * right[1]
    return lateral, _wrap_deg(np.degrees(yaw - ly))


def start_state(vehicle: Vehicle, run) -> VehicleState:
    n0 = run["n0"]
    hist = slice(n0 - 1, n0 - 1 - HISTORY, -1)
    s = VehicleState.at(run["x"][n0], run["y"][n0], run["yaw"][n0], run["speed"][n0],
                        throttle=run["thr"][hist], brake=run["brk"][hist])
    return vehicle.settle_steer(s, run["steer"][n0 - 20: n0])


def replay(vehicle: Vehicle, run, n1: int):
    """Feed the logged commands of ticks ``n0 .. n1 - 1`` to the proxy."""
    n0 = run["n0"]
    out = vehicle.replay(start_state(vehicle, run), run["thr"][n0:n1], run["brk"][n0:n1], run["steer"][n0:n1])
    return {k: v[0] for k, v in out.items()}


def replay_steering(vehicle: Vehicle, run, n1: int):
    """Feed the logged steer commands to the proxy and take the speed from the log."""
    n0, p = run["n0"], vehicle.p
    s = start_state(vehicle, run)
    x, y, yaw, delta = s.x, s.y, s.yaw, s.delta
    out = [(x[0], y[0], yaw[0])]
    for k in range(n0, n1):
        delta_n = steer_update(p, delta, run["steer"][k])
        v = 0.5 * (run["speed"][k] + run["speed"][k + 1])
        yaw_n = yaw + yaw_rate(p, v, 0.5 * (delta + delta_n)) * TICK
        x, y = advance_pose(p, x, y, yaw, yaw_n, v)
        yaw, delta = yaw_n, delta_n
        out.append((x[0], y[0], yaw[0]))
    arr = np.array(out)
    return dict(x=arr[:, 0], y=arr[:, 1], yaw=arr[:, 2], v=run["speed"][n0: n1 + 1])


def speed_control(v: float, v_target: float):
    """The staged agent's speed loop."""
    err = v_target - v
    if v_target < 0.05 and v < 0.3:
        return 0.0, 1.0
    if err >= -0.3:
        return (float(np.clip(0.25 + 0.6 * err, 0.0, 1.0)) if err > -0.05 else 0.0), 0.0
    return 0.0, float(np.clip(-0.35 * err, 0.0, 1.0))


def predict(vehicle: Vehicle, run, max_steer_deg: float = 70.0):
    """Run the staged controller on the proxy from the state at the primitive start."""
    rows, width = run["rows"], run["lane_width"]
    s = start_state(vehicle, run)
    trace = [(float(s.x[0]), float(s.y[0]), float(s.yaw[0]), float(s.v[0]))]
    off_count, aborted_row = 0, None
    for tick in range(len(rows) * ROW_TICKS + 60):
        k = tick // ROW_TICKS
        if aborted_row is None and k < len(rows):
            row = rows[k]
            steer = float(np.clip(row["steer_deg"] / max_steer_deg, -1.0, 1.0))
            thr, brk = speed_control(float(s.v[0]), row["speed"])
            lat, _ = lane_frame(run, s.x[0], s.y[0], s.yaw[0])
            off = lat < -1.5 * width or lat > 0.5 * width
            off_count = off_count + 1 if off else 0
            if off_count >= GUARD_TICKS:
                aborted_row = k
        elif aborted_row is None:
            break                                    # all rows executed: handed back
        if aborted_row is not None:
            thr, brk, steer = 0.0, 1.0, 0.0
            if float(s.v[0]) < 0.05:
                break
        s = vehicle.step(s, thr, brk, steer)
        trace.append((float(s.x[0]), float(s.y[0]), float(s.yaw[0]), float(s.v[0])))
    arr = np.array(trace)
    return dict(x=arr[:, 0], y=arr[:, 1], yaw=arr[:, 2], v=arr[:, 3], aborted_row=aborted_row)


def _against(run, sl, lat_c, head_c, sim) -> Dict[str, float]:
    lat, head = lane_frame(run, sim["x"], sim["y"], sim["yaw"])
    m = min(len(lat), len(lat_c))
    return {"peak_heading_deg": float(np.abs(head[:m]).max()),
            "heading_err_max_deg": float(np.abs(_wrap_deg(head[:m] - head_c[:m])).max()),
            "lateral_err_max_m": float(np.abs(lat[:m] - lat_c[:m]).max()),
            "speed_err_max": float(np.abs(sim["v"][:m] - run["speed"][sl][:m]).max())}


def check(vehicle: Vehicle, run) -> Dict[str, object]:
    n0 = run["n0"]
    n1 = n0 + sum(1 for s in run["state"] if s == "primitive")     # abort or hand-back tick
    sl = slice(n0, n1 + 1)
    lat_c, head_c = lane_frame(run, run["x"][sl], run["y"][sl], run["yaw"][sl])
    assert np.abs(lat_c - run["lateral"][sl]).max() < 0.15, "lane is not straight over the maneuver"

    sims = {"steering": replay_steering(vehicle, run, n1), "replay": replay(vehicle, run, n1),
            "predict": predict(vehicle, run)}
    out: Dict[str, object] = {
        "run": run["name"], "counter_steer_s": run["counter_steer"], "seconds": float((n1 - n0) * TICK),
        "carla": {"aborted_row": run["aborted_row"], "peak_heading_deg": float(np.abs(head_c).max()),
                  "peak_left_m": float(-lat_c.min())},
    }
    curves = {"carla": (lat_c, head_c, run["speed"][sl])}
    for name, sim in sims.items():
        out[name] = _against(run, sl, lat_c, head_c, sim)
        lat, head = lane_frame(run, sim["x"], sim["y"], sim["yaw"])
        curves[name] = (lat, head, sim["v"])
    out["predict"]["aborted_row"] = sims["predict"]["aborted_row"]
    out["_curves"] = curves
    return out


def verdict(results: List[Dict[str, object]]) -> Dict[str, object]:
    same_outcome = all(r["carla"]["aborted_row"] == r["predict"]["aborted_row"] for r in results)
    peak = max(abs(r["predict"]["peak_heading_deg"] - r["carla"]["peak_heading_deg"]) for r in results)
    lateral = max(r["predict"]["lateral_err_max_m"] for r in results)
    go = same_outcome and peak <= MAX_HEADING_ERR_DEG and lateral <= MAX_LATERAL_ERR_M
    diagnostics = {f"{name}_{key}": max(r[name][key] for r in results)
                   for name in ("steering", "replay") for key in ("heading_err_max_deg", "lateral_err_max_m")}
    return {"go": bool(go), "predicted_outcomes_match": bool(same_outcome),
            "predicted_peak_heading_err_deg": peak, "predicted_lateral_err_m": lateral,
            "thresholds": {"heading_deg": MAX_HEADING_ERR_DEG, "lateral_m": MAX_LATERAL_ERR_M},
            "open_loop_diagnostics": diagnostics}


def plot(results, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, len(results), figsize=(4.2 * len(results), 7.5), sharex="col", squeeze=False)
    style = {"carla": dict(color="k", lw=2.2), "steering": dict(color="tab:green", lw=1.2),
             "replay": dict(color="tab:blue", lw=1.2), "predict": dict(color="tab:red", lw=1.4, ls="--")}
    for j, r in enumerate(results):
        for name, (lat, head, speed) in r["_curves"].items():
            t = np.arange(len(lat)) * TICK
            axes[0, j].plot(t, lat, label=name, **style[name])
            axes[1, j].plot(t, head, **style[name])
            axes[2, j].plot(t, speed, **style[name])
        axes[0, j].set_title(f"{r['run']}  (counter-steer {r['counter_steer_s']:g} s)", fontsize=9)
        axes[2, j].set_xlabel("time since primitive start (s)")
    for ax, label in zip(axes[:, 0], ("lateral offset (m, + right)", "heading vs lane (deg)", "speed (m/s)")):
        ax.set_ylabel(label)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proxy", type=Path, default=ARTIFACTS / "proxy")
    args = ap.parse_args()
    vehicle = Vehicle.load(args.proxy)
    results = [check(vehicle, load_run(d)) for d in sorted(STAGED_RUNS.iterdir()) if (d / "tick.jsonl").exists()]
    plot(results, args.proxy / "route21.png")
    report = {"verdict": verdict(results),
              "runs": [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]}
    (args.proxy / "route21.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
