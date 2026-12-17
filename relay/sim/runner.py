"""Runners: (library, tasks) -> results.

A :class:`Task` is one rollout of a case under one seed.  The seed fixes
everything random about the rollout, so running the same task under two
libraries is a *paired* comparison:

* the arguments.  On the vehicle they are not chosen by System 2: the onboard
  verifier scores a grid of profiles over the primitive's ranges and the best
  passing one is executed (:mod:`relay.library.search`, :mod:`relay.sim.verifier`).
  ``draw="onboard"`` does exactly that from the (perturbed) start state;
  ``draw="default"`` does it from the logged start state without perturbation.
  ``draw="uniform"`` draws the arguments uniformly in the range instead, which
  asks whether *every* choice in the range is safe; its plan must still pass
  the verifier, as any plan on the vehicle must;
* a small perturbation of the start pose and speed (not for ``default``).

A primitive the verifier does not let through (no passing profile, or a
uniform draw whose plan fails) is not executed: routing falls back, and the
rollout ends as a decline with status ``verifier_rejected``.  Setting
``RELAY_VERIFIER=off`` (or ``ProxyRunner(verifier=False)``) removes the
verifier; ``onboard`` and ``default`` then use the primitive's default
arguments clipped to the range.  For diagnosis and tests of the loop only.

:class:`ProxyRunner` executes tasks in the calibrated proxy across worker
processes.  Library code is written by a model, so each rollout runs under a
wall-clock limit and any exception becomes an ``error`` result instead of
taking the loop down.

Scoring a single maneuver: a route-level run in CARLA has a success bit, the
proxy has the outcome of one maneuver.  ``success`` (the primitive ran to its
exit without touching anything) scores 1.  A primitive that *declines*
(not applicable, or aborts without contact) hands the step back to routing,
which is neither a failure nor a completed maneuver: it scores
``DECLINE_CREDIT``, and so does a plan the verifier rejects.  A collision, leaving the road, a timeout or an error
scores 0.
"""
from __future__ import annotations

import hashlib
import math
import os
import signal
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

from relay.library.spec import Arg, Primitive
from relay.library.store import Library, load_library
from relay.paths import ARTIFACTS
from relay.sim.cases import Case, world_of
from relay.sim.trace import FailureTrace

DECLINE_CREDIT = 0.5
UNSAFE = ("collision", "off_road")
DRAWS = ("onboard", "uniform", "default")
DECLINES = ("not_applicable", "abort", "verifier_rejected")
# Primitives the harness executes even when no profile passes the verifier: brake is the
# safety fallback ("fixed-duration safety fallback" in the orchestrator's commit-hold path).
SAFETY_FALLBACK = ("brake",)
START_JITTER = {"lateral_m": 0.10, "heading_deg": 1.0, "speed_frac": 0.05}
ROLLOUT_TIMEOUT_S = 60.0         # wall clock, per rollout


@dataclass(frozen=True)
class Task:
    case: Case
    seed: int = 0
    draw: str = "default"
    measures: Tuple[Tuple[str, str], ...] = ()        # (quantity, where) pairs to read off the trace
    box: Optional[Mapping[str, Tuple[float, float]]] = None   # ranges to use in place of the library's

    def __post_init__(self) -> None:
        if self.draw not in DRAWS:
            raise ValueError(f"draw must be one of {DRAWS}, got {self.draw!r}")


@dataclass
class Result:
    case: str
    primitive: str
    seed: int
    draw: str
    outcome: str                     # success | stall | collision | off_road | error
    status: str = ""
    reason: str = ""
    duration_s: float = 0.0
    hit: Optional[str] = None
    symptom: str = ""
    last_step: str = ""
    args: Dict[str, Any] = field(default_factory=dict)
    measures: Dict[str, Optional[float]] = field(default_factory=dict)   # "quantity@where" -> value
    verifier: Dict[str, Any] = field(default_factory=dict)     # onboard verifier: eligible, feasible, score
    triggers_per_km: Optional[float] = None      # route-level cost c_1 (CARLA runs only)
    must_progress: bool = False      # the case's route got stuck there: a decline is no way out either

    @property
    def score(self) -> float:
        if self.outcome == "success":
            return 1.0
        if self.outcome == "stall" and self.status in DECLINES and not self.must_progress:
            return DECLINE_CREDIT
        return 0.0

    @property
    def failed(self) -> bool:
        return (self.outcome in UNSAFE or self.outcome == "error" or self.status == "timeout"
                or (self.must_progress and self.outcome == "stall"))

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)


def measure_key(quantity: str, where: str = "") -> str:
    return f"{quantity}@{where}"


@dataclass(frozen=True)
class Stats:
    n: int = 0
    success: float = 0.0             # S: mean score
    unsafe: float = 0.0              # kappa: share of rollouts ending in a collision or off the road
    completed: float = 0.0           # share that ran the primitive to its exit
    errors: float = 0.0
    recovery_time_s: float = 0.0     # c_2: mean time spent in the maneuver
    triggers_per_km: Optional[float] = None      # c_1

    @classmethod
    def of(cls, results: Sequence[Result]) -> "Stats":
        n = len(results)
        if not n:
            return cls()
        trig = [r.triggers_per_km for r in results if r.triggers_per_km is not None]
        return cls(n=n, success=sum(r.score for r in results) / n,
                   unsafe=sum(r.outcome in UNSAFE for r in results) / n,
                   completed=sum(r.outcome == "success" for r in results) / n,
                   errors=sum(r.outcome == "error" for r in results) / n,
                   recovery_time_s=sum(r.duration_s for r in results) / n,
                   triggers_per_km=(sum(trig) / len(trig)) if trig else None)

    def to_json(self) -> Dict[str, Any]:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


class Runner(Protocol):
    def run(self, library: Path, tasks: Sequence[Task]) -> List[Result]: ...

    def trace(self, library: Path, case: Case, seed: int = 0, draw: str = "default") -> FailureTrace: ...


# --------------------------------------------------------------------------- one rollout
def _rng(case: Case, seed: int) -> np.random.Generator:
    h = hashlib.sha256(f"{case.id}|{seed}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def draw_args(primitive: Primitive, ranges: Mapping[str, Any], case: Case, seed: int, draw: str) -> Dict[str, Any]:
    """Arguments of one rollout without the verifier: uniform in the range, or the defaults clipped to it."""
    rng = _rng(case, seed)
    args = [a for a in primitive.args if isinstance(a, Arg)]
    unit = rng.random(len(args))                 # drawn in a fixed order, whichever draw is used
    values: Dict[str, Any] = {k: v for k, v in case.values.items() if any(a.name == k for a in primitive.args)}
    for a, u in zip(args, unit):
        lo, hi = ranges.get(a.name) or a.range
        values[a.name] = float(lo + u * (hi - lo)) if draw == "uniform" else a.resolve(None, (lo, hi))
    return values


_VERIFIER: Optional[bool] = None             # set per batch by the runner; None: the environment decides


def verifier_on() -> bool:
    if _VERIFIER is not None:
        return _VERIFIER
    return os.environ.get("RELAY_VERIFIER", "on").lower() not in ("off", "0", "false", "no")


def start_state(case: Case, seed: int, draw: str, speed: float) -> Tuple[Tuple[float, float, float], float]:
    if draw == "default":
        return (0.0, 0.0, 0.0), speed
    rng = np.random.default_rng(_rng(case, seed).integers(1 << 62) ^ 0x5EED)
    lat, head, frac = rng.standard_normal(3)
    pose = (float(lat) * START_JITTER["lateral_m"], 0.0, math.radians(float(head) * START_JITTER["heading_deg"]))
    return pose, max(0.0, speed * (1.0 + float(frac) * START_JITTER["speed_frac"]))


@lru_cache(maxsize=1)
def _vehicle():
    from relay.sim.vehicle import Vehicle

    return Vehicle.load(ARTIFACTS / "proxy")


@lru_cache(maxsize=256)
def _world(case: Case):
    return world_of(case)


@lru_cache(maxsize=256)
def _frame(case: Case):
    from relay.sim.verifier import frame_of

    return frame_of(case, _world(case))


def _declined(values: Mapping[str, Any], reason: str, start_contact: Tuple[str, ...] = ()):
    from relay.sim.proxy_env import Episode

    return Episode("stall", "verifier_rejected", reason, [], [], 0, None, start_contact, dict(values))


def _lane_heading(lane, xy) -> float:
    pts = np.asarray(lane.center.points)
    i = int(np.argmin(np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1])))
    a, b = pts[max(i - 1, 0)], pts[min(i + 1, len(pts) - 1)]
    return math.atan2(b[0] - a[0], b[1] - a[1])


def _poses(plan, scene, values) -> str:
    """Where the planned ego stands at each transition of a declined plan: offsets from the route
    lane and the side lane centres (m, + = right) and heading relative to the route lane (deg)."""
    side = scene.lane(values.get("side", "left")) if hasattr(scene, "lane") else None
    out = []
    for tr in plan.transitions:
        smp = next((x for x in plan.samples if x.t >= tr.t - 1e-6), plan.samples[-1] if plan.samples else None)
        if smp is None:
            xy, heading = (0.0, 0.0), 0.0
        else:
            xy, heading = (smp.x, smp.y), smp.heading
        _, d_route = scene.route_lane.center.project(np.array(xy))
        rel = math.degrees((heading - _lane_heading(scene.route_lane, xy) + math.pi) % (2 * math.pi) - math.pi)
        txt = f"{tr.dst}@{tr.t:.1f}s[{tr.guard}] route {d_route:+.2f} m"
        if side is not None:
            txt += f", side lane {side.center.project(np.array(xy))[1]:+.2f} m"
        out.append(txt + f", heading {rel:+.0f} deg")
    return "; ".join(out)


def rollout(library: Library, task: Task) -> FailureTrace:
    """Roll the library's primitive out on the task's case (in this process)."""
    from relay.sim.proxy_env import run

    case = task.case
    primitive = library[case.primitive]
    ranges = dict(library.range_of(case.primitive))
    if task.box:
        ranges.update({k: tuple(v) for k, v in task.box.items()})
    world = _world(case)
    start, speed = start_state(case, task.seed, task.draw, world.base.ego.speed_mps)
    values = draw_args(primitive, ranges, case, task.seed, task.draw)
    onboard: Dict[str, Any] = {}
    episode = None
    if verifier_on():
        from relay.sim import verifier as V

        frame, probe = _frame(case)
        ctx = V.context(world.perceived(0.0), frame, probe, start=start, speed=speed)
        scene = world.perceived(0.0).reframe(*start, speed_mps=speed)
        if task.draw == "uniform":
            leaf = V.check_plan(primitive, scene, values, ranges, ctx)
            ok = leaf.check is not None and leaf.check.accepted
            onboard = {"eligible": ok, "score": None if leaf.check is None else round(leaf.check.score, 4),
                       "flags": [] if leaf.check is None else list(leaf.check.flags)}
            if not ok:
                episode = _declined(values, "no plan" if leaf.check is None else
                                    "verifier rejected the plan: " + ", ".join(leaf.check.flags))
        else:
            fixed = {k: v for k, v in values.items() if k in case.values}
            choice = V.choose(primitive, scene, fixed, ranges, ctx)
            onboard = choice.scorecard()
            if choice.args is None and primitive.name in SAFETY_FALLBACK:
                onboard["safety_fallback"] = True            # executed with its default arguments anyway
            elif choice.args is None and choice.leaves and all(l.check is None for l in choice.leaves):
                # no profile even produced a plan: the primitive itself declined.  Keep its own
                # transitions and reason in the trace, not just the verifier's 0/N.
                from relay.library.execute import unroll

                plan = unroll(primitive, scene, choice.leaves[0].args, ranges=ranges)
                episode = _declined(choice.leaves[0].args,
                                    f"no profile produced a plan (0/{len(choice.leaves)}); "
                                    f"the primitive ended '{plan.status}': {plan.reason or '-'}; "
                                    f"ego at each transition: {_poses(plan, scene, choice.leaves[0].args)}")
                episode.transitions = list(plan.transitions)
            elif choice.args is None:
                episode = _declined(values, f"no profile passed the verifier (0/{len(choice.leaves)})")
            else:
                values = choice.args
    if episode is None:
        episode = run(primitive, world.perceived, values, truth=world.truth, vehicle=_vehicle(),
                      ranges=ranges, speed=speed, start=start, at_fault_only=case.source != "synthetic")
    episode.onboard = onboard
    return FailureTrace(case=case, library=library.digest, episode=episode, world=world, seed=task.seed)


def result_of(trace: FailureTrace, task: Task) -> Result:
    from relay.structure import tools_q

    ep = trace.episode
    out = Result(case=task.case.id, primitive=task.case.primitive, seed=task.seed, draw=task.draw,
                 outcome=ep.outcome, status=ep.status, reason=ep.reason, duration_s=round(ep.duration, 3),
                 hit=ep.hit, symptom=tools_q.symptom(trace), last_step=tools_q._last_step(trace),
                 args={k: v for k, v in ep.args.items()}, verifier=dict(getattr(ep, "onboard", {}) or {}),
                 must_progress=task.case.must_progress)
    if out.must_progress and out.outcome == "stall" and not out.symptom:
        out.symptom = f"declined/{ep.status or 'stall'}"
    for quantity, where in task.measures:
        try:
            value = tools_q.measure(trace, quantity, where)
        except ValueError:
            value = math.nan
        out.measures[measure_key(quantity, where)] = None if math.isnan(value) or math.isinf(value) else value
    return out


class _Timeout(Exception):
    pass


def _alarm(_signum, _frame):
    raise _Timeout()


def _guarded(library: Library, task: Task, timeout_s: float) -> Result:
    """One rollout that cannot hang or raise."""
    use_alarm = timeout_s > 0 and hasattr(signal, "setitimer")
    try:
        if use_alarm:
            previous = signal.signal(signal.SIGALRM, _alarm)
            signal.setitimer(signal.ITIMER_REAL, timeout_s)
        return result_of(rollout(library, task), task)
    except _Timeout:
        return _error(task, f"rollout exceeded {timeout_s:g} s of wall clock", status="timeout")
    except Exception as exc:                      # model-written code: anything can happen
        return _error(task, f"{type(exc).__name__}: {exc}")
    finally:
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, previous)


def _error(task: Task, reason: str, status: str = "error") -> Result:
    return Result(case=task.case.id, primitive=task.case.primitive, seed=task.seed, draw=task.draw,
                  outcome="error", status=status, reason=reason[:300], symptom="error",
                  must_progress=task.case.must_progress)


def _run_chunk(library_dir: str, tasks: List[Task], timeout_s: float,
               verifier: Optional[bool] = None) -> List[Result]:
    global _VERIFIER
    _VERIFIER = verifier
    try:
        library = load_library(Path(library_dir))
    except Exception as exc:
        return [_error(t, f"library does not load: {type(exc).__name__}: {exc}") for t in tasks]
    return [_guarded(library, t, timeout_s) for t in tasks]


def _init_worker() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"


# --------------------------------------------------------------------------- the proxy runner
class ProxyRunner:
    """Rollouts in the calibrated proxy.  ``workers=0`` runs them in this process.

    ``verifier=False`` runs without the onboard verifier (diagnosis and tests of
    the loop's mechanics); ``None`` leaves it to ``RELAY_VERIFIER``.
    """

    def __init__(self, workers: Optional[int] = None, timeout_s: float = ROLLOUT_TIMEOUT_S,
                 chunk: int = 4, verifier: Optional[bool] = None) -> None:
        self.verifier = verifier
        if workers is None:
            workers = min(48, max(1, (os.cpu_count() or 2) // 2))
        self.workers, self.timeout_s, self.chunk = int(workers), float(timeout_s), int(chunk)
        self.rollouts = 0                        # rollouts run so far (the cost every trial is charged in)
        self._pool: Optional[ProcessPoolExecutor] = None

    def _executor(self) -> ProcessPoolExecutor:
        if self._pool is None:
            import multiprocessing

            self._pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"),
                                             initializer=_init_worker)
        return self._pool

    def run(self, library: Path, tasks: Sequence[Task]) -> List[Result]:
        tasks = list(tasks)
        self.rollouts += len(tasks)
        if not tasks:
            return []
        if self.workers <= 0:
            return _run_chunk(str(library), tasks, self.timeout_s, self.verifier)
        size = max(1, min(self.chunk, math.ceil(len(tasks) / self.workers)))
        chunks = [tasks[i:i + size] for i in range(0, len(tasks), size)]
        futures = [self._executor().submit(_run_chunk, str(library), c, self.timeout_s, self.verifier) for c in chunks]
        out: List[Result] = []
        broken = False
        for chunk, fut in zip(chunks, futures):
            try:
                out.extend(fut.result(timeout=self.timeout_s * len(chunk) + 120.0))
            except BrokenProcessPool:
                broken = True
                out.extend(_error(t, "worker process died") for t in chunk)
            except Exception as exc:
                broken = broken or isinstance(exc, TimeoutError)
                out.extend(_error(t, f"{type(exc).__name__}: {exc}") for t in chunk)
        if broken:
            self.close()
        return out

    def trace(self, library: Path, case: Case, seed: int = 0, draw: str = "default") -> FailureTrace:
        """The full record of one rollout, for the diagnostic tools (runs in this process)."""
        global _VERIFIER
        self.rollouts += 1
        _VERIFIER = self.verifier
        return rollout(load_library(Path(library)), Task(case, seed, draw))

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def __enter__(self) -> "ProxyRunner":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
