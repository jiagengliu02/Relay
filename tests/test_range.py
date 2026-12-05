"""Range refinement on a problem with a known answer (no simulator: outcomes follow a rule on the arguments)."""
import numpy as np
import pytest

from relay.library import LibraryStore
from relay.range import PPOConfig, RangeConfig, RangeEnv, RangePolicy, log_volume, refine, train
from relay.sim.cases import Case
from relay.sim.runner import Result, draw_args

SAFE_SPEED = 1.1          # creep succeeds below this speed and collides above it


class RuleRunner:
    """Draws arguments exactly as the proxy runner does; the outcome is a rule on the drawn speed."""

    def __init__(self, safe_speed=SAFE_SPEED):
        self.safe_speed, self.rollouts = safe_speed, 0
        self.primitive = LibraryStore().load("v0000")["creep"]

    def run(self, library, tasks):
        self.rollouts += len(tasks)
        out = []
        for t in tasks:
            args = draw_args(self.primitive, dict(t.box or {}), t.case, t.seed, t.draw)
            ok = args["speed_mps"] <= self.safe_speed
            out.append(Result(t.case.id, "creep", t.seed, t.draw, "success" if ok else "collision",
                              "exit" if ok else "cut", args=args, duration_s=2.0))
        return out


CASES = [Case("rule", k, "creep", {}, "synthetic") for k in range(3)]
CFG = RangeConfig(K=6, target_seeds=16, regression_seeds=0, tau_S=0.5, w_min=0.3)


def make_env(runner=None, cfg=CFG, box=None):
    runner = runner or RuleRunner()
    return RangeEnv(runner, LibraryStore().path("v0000"), runner.primitive, box, CASES, [], cfg)


def test_width_is_normalized():
    prim = LibraryStore().load("v0000")["creep"]
    args = list(prim.args)
    envelope = {a.name: a.envelope for a in args}
    narrow = {a.name: (a.envelope[0], a.envelope[0] + 0.02 * (a.envelope[1] - a.envelope[0])) for a in args}
    assert log_volume(envelope, args, 0.02) == pytest.approx(1.0)
    assert log_volume(narrow, args, 0.02) == pytest.approx(0.0, abs=1e-9)


def test_moves_change_the_box_and_the_reward_is_the_gain():
    env = make_env()
    obs = env.reset()
    assert obs.args.shape[0] == 2 and env.current.box == env.box0 and env.current.target.success < 1.0
    names = [a.name for a in env.args]
    lower_hi = [next(i for i, m in enumerate(__import__("relay.range.env", fromlist=["MOVES"]).MOVES)
                     if m == (0, -1)) if n == "speed_mps" else 0 for n in names]
    q0 = env.current.q
    _, reward, done = env.step(lower_hi, stop=False)
    lo, hi = env.current.box["speed_mps"]
    assert (lo, hi) == pytest.approx((0.5, 2.0 - 0.1 * 2.8)) and not done
    assert reward == pytest.approx(env.current.q - q0 - CFG.lambda_n)          # "difference" reward
    assert env.current.target.success > env.visited[0].target.success      # fewer unsafe speeds are drawn
    _, r_stop, done = env.step([0, 0], stop=True)
    assert done and r_stop == 0.0 and env.k == 1
    level = make_env(cfg=RangeConfig(K=2, target_seeds=4, regression_seeds=0, reward="level"))
    level.reset()
    _, r, _ = level.step([0, 0], stop=False)
    assert r == pytest.approx(level.current.q - level.cfg.lambda_n)          # the paper's literal r_k


def test_jump_and_projection():
    env = make_env()
    env.reset()
    ev = env.jump({"speed_mps": (0.9, 0.2)})                                 # swapped bounds, below the envelope
    assert ev.box["speed_mps"] == pytest.approx((0.2, 0.9)) and ev.target.success == 1.0 and env.k == 1
    assert env.result().box == ev.box and not env.result().collapsed
    tiny = env.jump({"speed_mps": (1.0, 1.0)})
    assert tiny.box["speed_mps"][1] - tiny.box["speed_mps"][0] == pytest.approx(0.02 * 2.8)


def test_collapse_when_no_admissible_range_works():
    env = make_env(RuleRunner(safe_speed=0.0))                               # nothing succeeds anywhere
    out = refine(RangePolicy(seed=0), env, seed=0)
    assert out.collapsed and out.chosen is None and out.box == env.box0
    assert max(e.target.success for e in out.visited) == 0.0


def test_ppo_learns_to_cut_the_unsafe_end():
    cfg = PPOConfig(iterations=30, episodes=8, epochs=4, lr=3e-3)
    policy = RangePolicy(seed=0)
    before = [refine(policy, make_env(), seed=s) for s in range(8)]
    log = train(policy, [make_env], cfg, seed=0)
    after = [refine(policy, make_env(), seed=s) for s in range(8)]
    assert policy.updates == cfg.iterations and len(log) == cfg.iterations
    early = np.mean([row["mean_return"] for row in log[:5]])
    late = np.mean([row["mean_return"] for row in log[-5:]])
    assert late > early + 0.1
    q = lambda runs: np.mean([r.visited[-1].q for r in runs])                # where the policy ended, not the best seen
    hi = lambda runs: np.mean([r.visited[-1].box["speed_mps"][1] for r in runs])
    assert q(after) > q(before) and hi(after) < hi(before)
    # the learned policy is the same object after a save and a load
    import tempfile, pathlib
    path = pathlib.Path(tempfile.mkdtemp()) / "psi.pt"
    policy.save(path)
    again = refine(RangePolicy.load(path), make_env(), seed=3)
    assert again.box == after[3].box
