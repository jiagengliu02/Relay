"""Unroll a primitive graph into a plan, and step it at run time.

``unroll`` walks the graph from a node with predicted scenes and returns a
:class:`Plan`: the planned motion, which step owns each part of it, and every
transition taken with the guard that allowed it.  The harness passes the plan's
0.5 s rows to the verifier and then to System 0.

``Execution`` is the run-time counterpart.  While the vehicle carries out a
plan it re-evaluates the same guards on the live scene: interrupt edges on
every tick, ordinary edges whenever a step finishes.  After each finished step
the remainder is unrolled again from the live state, so a guard that turns out
differently from its prediction (the gap did not open, the obstacle is longer
than it looked) changes the path through the graph.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from relay.library.spec import ABORT, EXIT, START, Edge, Primitive, node_name
from relay.library.rollout import FINE_DT, ROW_DT, Rollout, Sample
from relay.library.scene import Scene

ROW_EVERY = int(round(ROW_DT / FINE_DT))


@dataclass(frozen=True)
class Transition:
    t: float
    src: str
    dst: str
    guard: str
    interrupt: bool = False


@dataclass(frozen=True)
class Segment:
    """One pass through a step."""

    step: str
    t0: float
    t1: float


@dataclass
class Plan:
    primitive: str
    args: Dict[str, Any]
    status: str                        # exit | abort | not_applicable
    reason: str
    t0: float                          # primitive time at which this plan starts
    samples: List[Sample] = field(default_factory=list)       # 20 Hz
    segments: List[Segment] = field(default_factory=list)
    transitions: List[Transition] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "exit"

    @property
    def duration(self) -> float:
        return self.samples[-1].t - self.t0 if self.samples else 0.0

    def rows(self) -> Dict[str, np.ndarray]:
        """Plan rows every 0.5 s: what the verifier and System 0 consume.

        A row holds the pose and speed reached at its end and the wheel angle
        held on the way there (the mean over the row), which System 0 applies
        as feed-forward while it drives toward that pose.
        """
        n = len(self.samples)
        idx = list(range(ROW_EVERY - 1, n, ROW_EVERY))
        if n and (not idx or idx[-1] != n - 1):
            idx.append(n - 1)
        pick = [self.samples[i] for i in idx]
        starts = [0] + [i + 1 for i in idx[:-1]]
        steer = [float(np.mean([s.steer for s in self.samples[a: b + 1]])) for a, b in zip(starts, idx)]
        return {
            "t": np.array([s.t for s in pick]),
            "xy": np.array([[s.x, s.y] for s in pick]).reshape(-1, 2),
            "heading": np.array([s.heading for s in pick]),
            "speed": np.array([s.speed for s in pick]),
            "steer": np.array(steer),
            "step": np.array([s.step for s in pick]),
        }

    def segment_at(self, t: float) -> Optional[int]:
        for i, seg in enumerate(self.segments):
            if seg.t0 - 1e-9 <= t < seg.t1 - 1e-9:
                return i
        return None

    def path(self) -> List[str]:
        """Steps in the order they run, consecutive repeats merged."""
        out: List[str] = []
        for seg in self.segments:
            if not out or out[-1] != seg.step:
                out.append(seg.step)
        return out


def _first(edges: List[Edge], ro: Rollout, scene: Scene, a, p) -> Optional[Edge]:
    for e in edges:
        if e.guard is None or e.guard(ro, scene, a, p):
            return e
    return None


def unroll(primitive: Primitive, scene: Scene, values: Optional[Mapping[str, Any]] = None, *,
           ranges: Optional[Mapping[str, Any]] = None, params: Optional[Mapping[str, Any]] = None,
           after: str = START, take: Optional[Edge] = None,
           rollout: Optional[Rollout] = None,
           max_passes: int = 80, max_sec: float = 40.0) -> Plan:
    """Walk the graph from ``after`` and return the resulting plan.

    ``scene`` is the scene observed when the rollout starts; objects are
    predicted forward at constant velocity as the rollout advances.  ``take``
    forces the first transition (an interrupt edge that already fired).
    """
    a = primitive.bind(values, ranges)
    p = primitive.p(params)
    ro = rollout if rollout is not None else Rollout(scene.ego.limits, speed=scene.ego.speed_mps)
    t_start = ro.t
    first_sample = len(ro.samples)
    plan = Plan(primitive=primitive.name, args=vars(a).copy(), status="abort", reason="", t0=t_start)

    def finish(status: str, reason: str = "") -> Plan:
        plan.status, plan.reason = status, reason
        plan.samples = ro.samples[first_sample:]
        return plan

    node = node_name(after)
    forced: Optional[Edge] = take
    for _ in range(max_passes):
        now = scene.advance(ro.t - t_start)
        edge = forced or _first(primitive.out(node), ro, now, a, p)
        forced = None
        if edge is None:
            if node == START:
                return finish("not_applicable", "no entry condition holds")
            return finish("abort", f"no transition out of {node}")
        plan.transitions.append(Transition(ro.t, edge.src_name, edge.dst_name, edge.guard_name, edge.interrupt))
        if edge.dst == EXIT:
            return finish("exit")
        if edge.dst == ABORT:
            reason = edge.note or edge.guard_name
            return finish("not_applicable" if node == START else "abort", reason)

        dst = edge.dst_name
        if dst != node:
            ro.step_entered_t = ro.t
        ro.step = dst
        n0, seg_t0 = len(ro.samples), ro.t
        primitive.steps[dst](ro, now, a, p)

        # interrupt edges: checked at every plan row while the step runs
        interrupts = primitive.out(dst, interrupt=True)
        if interrupts:
            for k in range(n0 + ROW_EVERY - 1, len(ro.samples) - 1, ROW_EVERY):
                smp = ro.samples[k]
                probe = ro.fork()
                probe.restore(smp)
                hit = _first(interrupts, probe, scene.advance(smp.t - t_start), a, p)
                if hit is not None:
                    del ro.samples[k + 1:]
                    ro.restore(smp)
                    forced = hit
                    break
        if ro.t > seg_t0:
            plan.segments.append(Segment(dst, seg_t0, ro.t))
        node = dst
        if ro.t - t_start > max_sec:
            return finish("abort", f"plan longer than {max_sec:g} s")
    return finish("abort", f"more than {max_passes} step passes")


def applicable(primitive: Primitive, scene: Scene, values: Optional[Mapping[str, Any]] = None, *,
               ranges: Optional[Mapping[str, Any]] = None,
               params: Optional[Mapping[str, Any]] = None) -> bool:
    """Whether some edge out of START holds in ``scene`` (the menu gate)."""
    a = primitive.bind(values, ranges)
    ro = Rollout(scene.ego.limits, speed=scene.ego.speed_mps)
    edge = _first(primitive.out(START), ro, scene, a, primitive.p(params))
    return edge is not None and edge.dst != ABORT


class Execution:
    """Run-time state of one primitive invocation.

    Call :meth:`tick` once per control tick with the live scene (in the live
    ego frame).  It returns the plan to track from now on; ``replanned`` tells
    whether that plan is new and therefore expressed in the live frame.
    """

    def __init__(self, primitive: Primitive, scene: Scene,
                 values: Optional[Mapping[str, Any]] = None, *,
                 ranges: Optional[Mapping[str, Any]] = None,
                 params: Optional[Mapping[str, Any]] = None) -> None:
        self.primitive = primitive
        self.values, self.ranges, self.params = values, ranges, params
        self.a = primitive.bind(values, ranges)
        self.p = primitive.p(params)
        self.plan = unroll(primitive, scene, values, ranges=ranges, params=params)
        self.t = 0.0                           # primitive time
        self.replanned = True
        self.history: List[Transition] = list(self.plan.transitions)
        self._step: Optional[str] = None
        self._step_entered_t = 0.0
        self._sync_step()

    @property
    def done(self) -> bool:
        return self.t >= self.plan.t0 + self.plan.duration - 1e-9

    @property
    def status(self) -> str:
        """running | exit | abort | not_applicable"""
        return self.plan.status if self.done else "running"

    @property
    def step(self) -> Optional[str]:
        return self._step

    def _sync_step(self) -> None:
        i = self.plan.segment_at(self.t)
        name = self.plan.segments[i].step if i is not None else None
        if name != self._step:
            self._step, self._step_entered_t = name, self.t

    def _live_rollout(self, scene: Scene) -> Rollout:
        ro = Rollout(scene.ego.limits, speed=scene.ego.speed_mps, t=self.t)
        ro.step = self._step or ""
        ro.step_entered_t = self._step_entered_t
        return ro

    def _replan(self, scene: Scene, after: str, take: Optional[Edge] = None) -> None:
        self.plan = unroll(self.primitive, scene, self.values, ranges=self.ranges,
                           params=self.params, after=after, take=take,
                           rollout=self._live_rollout(scene))
        self.history.extend(self.plan.transitions)
        self.replanned = True

    def reroll(self, scene: Scene) -> bool:
        """Run the current step again from the live state (the edge that entered it, forced), so the
        plan starts where the vehicle actually is instead of where tracking should have put it.
        Returns whether a new plan was made."""
        i = self.plan.segment_at(self.t)
        if i is None:
            return False
        step = self.plan.segments[i].step
        tr = next((h for h in reversed(self.history) if h.dst == step), None)
        if tr is None:
            return False
        edge = next((e for e in self.primitive.out(tr.src)
                     if e.dst_name == step and e.guard_name == tr.guard), None)
        if edge is None:
            return False
        self._replan(scene, after=tr.src, take=edge)
        self._sync_step()
        return True

    def tick(self, scene: Scene, dt: float = FINE_DT) -> Plan:
        """Advance primitive time by ``dt`` and re-evaluate guards on the live scene."""
        self.replanned = False
        if self.done:
            return self.plan
        before = self.plan.segment_at(self.t)
        self.t += dt
        after = self.plan.segment_at(self.t)
        finished = before is not None and after != before
        if finished:
            # a step just completed: decide its outgoing edge on the live scene
            done_step = self.plan.segments[before].step
            self._replan(scene, after=done_step)
        elif after is not None:
            ints = self.primitive.out(self.plan.segments[after].step, interrupt=True)
            if ints:
                hit = _first(ints, self._live_rollout(scene), scene, self.a, self.p)
                if hit is not None:
                    self._replan(scene, after=hit.src_name, take=hit)
        self._sync_step()
        return self.plan
