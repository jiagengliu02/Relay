"""Range refinement as a sequential decision (the environment of the range policy).

State    the current box b_k inside the envelope U_p, structural features of
         the primitive, and statistics of the latest rollouts: target and
         regression success, the unsafe rate, and where in the box the failed
         rollouts were (per argument: lower, middle and upper third).
Action   for every continuous argument, move each bound by one step outward,
         inward or not at all (which together widen, shrink or shift the
         range), or stop.
Step     the new box is projected onto the envelope and evaluated with
         rollouts on the target and regression cases, half with the
         arguments the onboard verifier picks from its grid over the box
         and half drawn uniformly in the box (each plan must still pass the
         verifier).  Every
         evaluation uses the same seeds, so two boxes are compared on the same
         draws.
Reward   the quality of a box is the paper's

             q(b) = S - lambda_c * kappa + lambda_w * W(b)

         (S: mean of target and regression success, kappa: unsafe rate, W:
         normalized log-volume in [0, 1]).  With ``reward="level"`` the step
         reward is eq. (range_reward) as written, r_k = q(b_k) - lambda_n.
         The default ``"difference"`` pays r_k = q(b_k) - q(b_{k-1}) - lambda_n,
         whose return is the quality gained by the final box minus the step
         charges; under the level form a policy collects q at every step and
         has no reason to stop early while q exceeds lambda_n.

A refinement *collapses* when no visited box reaches target success tau_S with
W(b) >= w_min.  Otherwise it returns the admissible visited box of highest
quality.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from relay.library.spec import Arg, Primitive
from relay.rehearsal.paired import tasks_for
from relay.sim.cases import Case
from relay.sim.runner import Result, Runner, Stats

UNITS = ("m", "m/s", "m/s^2", "s", "deg")        # index len(UNITS) = anything else
MOVES = [(dl, dh) for dl in (-1, 0, 1) for dh in (-1, 0, 1)]     # per argument: (lower bound, upper bound)
N_MOVES = len(MOVES)
ARG_FEATURES = 10
GLOBAL_FEATURES = 12

Box = Dict[str, Tuple[float, float]]


@dataclass(frozen=True)
class RangeConfig:
    K: int = 6                       # most refinement steps
    step_frac: float = 0.10          # one move of a bound, as a fraction of the envelope
    min_width_frac: float = 0.02     # narrowest range, as a fraction of the envelope
    lambda_c: float = 1.0
    lambda_w: float = 0.3
    lambda_n: float = 0.02
    tau_S: float = 0.5               # target success a box must reach
    w_min: float = 0.3               # least normalized log-volume
    target_seeds: int = 6            # rollouts per target case and evaluation
    regression_seeds: int = 2
    reward: str = "difference"       # "difference" | "level"


@dataclass
class Evaluation:
    box: Box
    target: Stats
    regression: Stats
    W: float
    q: float
    S: float
    kappa: float
    where: Dict[str, Tuple[float, float, float, float]]   # arg -> failure share in thirds, corr(position, score)
    rollouts: int = 0

    def to_json(self) -> Dict[str, Any]:
        return {"box": {k: [round(v[0], 4), round(v[1], 4)] for k, v in self.box.items()},
                "S_tgt": round(self.target.success, 4), "S_reg": round(self.regression.success, 4),
                "kappa": round(self.kappa, 4), "W": round(self.W, 4), "q": round(self.q, 4)}


@dataclass
class Observation:
    args: np.ndarray                 # [d, ARG_FEATURES]
    units: np.ndarray                # [d] int
    globals: np.ndarray              # [GLOBAL_FEATURES]


@dataclass
class RangeResult:
    box: Box                         # the refined range (the parent's when the refinement collapsed)
    collapsed: bool
    steps: int
    rollouts: int
    visited: List[Evaluation] = field(default_factory=list)
    chosen: Optional[Evaluation] = None

    def to_json(self) -> Dict[str, Any]:
        return {"collapsed": self.collapsed, "steps": self.steps, "rollouts": self.rollouts,
                "chosen": self.chosen.to_json() if self.chosen else None,
                "visited": [e.to_json() for e in self.visited]}


def log_volume(box: Mapping[str, Tuple[float, float]], args: Sequence[Arg], min_width_frac: float) -> float:
    """W(b): 1 for the whole envelope, 0 for the narrowest range, mean over the arguments."""
    terms = []
    for a in args:
        lo, hi = box[a.name]
        frac = (hi - lo) / (a.envelope[1] - a.envelope[0])
        terms.append(1.0 - math.log(max(frac, min_width_frac)) / math.log(min_width_frac))
    return float(np.mean(terms)) if terms else 1.0


class RangeEnv:
    def __init__(self, runner: Runner, library: Path, primitive: Primitive, box: Optional[Mapping[str, Any]],
                 target: Sequence[Case], regression: Sequence[Case], config: RangeConfig = RangeConfig()) -> None:
        self.runner, self.library, self.primitive, self.cfg = runner, Path(library), primitive, config
        self.args: List[Arg] = [a for a in primitive.args
                                if isinstance(a, Arg) and a.envelope[1] > a.envelope[0]]
        self.target, self.regression = list(target), list(regression)
        self.box0: Box = {a.name: tuple(float(v) for v in ((box or {}).get(a.name) or a.range)) for a in self.args}
        self._cache: Dict[Tuple, Evaluation] = {}
        self.visited: List[Evaluation] = []
        self.rollouts = 0
        self.k = 0
        self.done = False
        self.current: Optional[Evaluation] = None

    # -- evaluation ----------------------------------------------------------------
    def _project(self, box: Box) -> Box:
        out: Box = {}
        for a in self.args:
            elo, ehi = a.envelope
            least = self.cfg.min_width_frac * (ehi - elo)
            lo, hi = box[a.name]
            lo, hi = max(elo, min(lo, ehi)), max(elo, min(hi, ehi))
            if hi - lo < least:                                  # keep the narrowest range, centred, inside U_p
                mid = min(ehi - 0.5 * least, max(elo + 0.5 * least, 0.5 * (lo + hi)))
                lo, hi = mid - 0.5 * least, mid + 0.5 * least
            out[a.name] = (float(lo), float(hi))
        return out

    def evaluate(self, box: Box) -> Evaluation:
        box = self._project(box)
        key = tuple((a.name, round(box[a.name][0], 6), round(box[a.name][1], 6)) for a in self.args)
        if key in self._cache:
            return self._cache[key]
        cfg = self.cfg
        t_tasks = tasks_for(self.target, range(cfg.target_seeds), box=box)
        r_tasks = tasks_for(self.regression, range(cfg.regression_seeds), box=box)
        results = self.runner.run(self.library, t_tasks + r_tasks)
        self.rollouts += len(results)
        tgt, reg = results[:len(t_tasks)], results[len(t_tasks):]
        ts, rs = Stats.of(tgt), Stats.of(reg)
        S = 0.5 * (ts.success + rs.success) if reg else ts.success
        kappa = Stats.of(results).unsafe
        W = log_volume(box, self.args, cfg.min_width_frac)
        ev = Evaluation(box, ts, rs, W, S - cfg.lambda_c * kappa + cfg.lambda_w * W, S, kappa,
                        self._where(box, results), len(results))
        self._cache[key] = ev
        return ev

    def _where(self, box: Box, results: Sequence[Result]) -> Dict[str, Tuple[float, float, float, float]]:
        """Per argument: share of failed rollouts in each third of its range, and corr(position, score)."""
        out = {}
        for a in self.args:
            lo, hi = box[a.name]
            pos = np.array([(r.args.get(a.name, lo) - lo) / max(hi - lo, 1e-9) for r in results])
            bad = np.array([r.score < 1.0 and r.outcome != "stall" for r in results], dtype=float)
            score = np.array([r.score for r in results])
            thirds = []
            for a0, a1 in ((-1e-9, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1 + 1e-9)):
                sel = (pos > a0) & (pos <= a1)
                thirds.append(float(bad[sel].mean()) if sel.any() else 0.0)
            corr = 0.0
            if len(pos) > 2 and pos.std() > 1e-6 and score.std() > 1e-6:
                corr = float(np.corrcoef(pos, score)[0, 1])
            out[a.name] = (*thirds, corr)
        return out

    def admissible(self, ev: Evaluation) -> bool:
        return ev.target.success >= self.cfg.tau_S - 1e-9 and ev.W >= self.cfg.w_min - 1e-9

    # -- episode -------------------------------------------------------------------
    def reset(self) -> Observation:
        self.k, self.done = 0, not self.args
        self.current = self.evaluate(self.box0)
        self.visited = [self.current]
        return self.observe()

    def step(self, moves: Sequence[int], stop: bool) -> Tuple[Observation, float, bool]:
        """Apply one action; returns ``(observation, reward, done)``."""
        if self.done:
            raise RuntimeError("the refinement has ended")
        if stop:
            self.done = True
            return self.observe(), 0.0, True
        cfg, box = self.cfg, {}
        for a, m in zip(self.args, moves):
            dl, dh = MOVES[int(m)]
            delta = cfg.step_frac * (a.envelope[1] - a.envelope[0])
            lo, hi = self.current.box[a.name]
            box[a.name] = (lo + dl * delta, hi + dh * delta)
        previous = self.current
        self.current = self.evaluate(box)
        self.visited.append(self.current)
        self.k += 1
        reward = self.current.q - cfg.lambda_n
        if cfg.reward == "difference":
            reward -= previous.q
        self.done = self.k >= cfg.K
        return self.observe(), float(reward), self.done

    def jump(self, box: Mapping[str, Sequence[float]]) -> Evaluation:
        """Move straight to ``box`` (arguments it does not name keep their range); counts as one step.

        For range setters that write a whole box at once: a hand-written range
        or one proposed by the coding model.
        """
        if self.current is None:
            self.reset()
        new = dict(self.current.box)
        for a in self.args:
            if a.name in box:
                lo, hi = (float(v) for v in box[a.name])
                new[a.name] = (min(lo, hi), max(lo, hi))
        self.current = self.evaluate(new)
        self.visited.append(self.current)
        self.k += 1
        self.done = self.k >= self.cfg.K
        return self.current

    def observe(self) -> Observation:
        ev, prim = self.current, self.primitive
        rows, units = [], []
        for a in self.args:
            elo, ehi = a.envelope
            span = ehi - elo
            lo, hi = ev.box[a.name]
            default = a.default if a.default is not None else 0.5 * (a.range[0] + a.range[1])
            low, mid, high, corr = ev.where[a.name]
            rows.append([(lo - elo) / span, (hi - elo) / span, (hi - lo) / span, (default - elo) / span,
                         low, mid, high, corr, float(lo > elo + 1e-9), float(hi < ehi - 1e-9)])
            units.append(UNITS.index(a.unit) if a.unit in UNITS else len(UNITS))
        guards = {e.guard.__name__ for e in prim.edges if e.guard is not None}
        g = [ev.target.success, ev.regression.success if ev.regression.n else 1.0, ev.kappa, ev.W,
             self.k / max(self.cfg.K, 1), float(self.admissible(ev)), ev.target.unsafe,
             len(self.args) / 8.0, len(prim.steps) / 8.0, len(guards) / 8.0, len(prim.params) / 16.0,
             float(any(e.interrupt for e in prim.edges))]
        return Observation(np.array(rows, dtype=np.float32).reshape(-1, ARG_FEATURES),
                           np.array(units, dtype=np.int64), np.array(g, dtype=np.float32))

    def result(self) -> RangeResult:
        ok = [e for e in self.visited if self.admissible(e)]
        if not ok:
            return RangeResult(dict(self.box0), True, self.k, self.rollouts, list(self.visited), None)
        best = max(ok, key=lambda e: e.q)
        if self.admissible(self.current) and self.current.q >= best.q - 1e-9:
            best = self.current                              # prefer where the policy ended
        return RangeResult(dict(best.box), False, self.k, self.rollouts, list(self.visited), best)
