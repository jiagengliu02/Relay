"""PPO for the range policy (Schulman et al., 2017), on fresh refinement episodes.

An episode is one refinement of one candidate's range: at most K steps, each
costing a batch of rollouts.  Episodes are short and few, so the update is the
plain clipped-surrogate form with generalized advantage estimation, run over
whole episodes without minibatching.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch

from relay.range.env import Observation, RangeEnv
from relay.range.policy import Action, RangePolicy


@dataclass(frozen=True)
class PPOConfig:
    iterations: int = 4              # collect-then-update cycles per refit
    episodes: int = 8                # episodes collected per cycle (cycling through the given refinements)
    epochs: int = 4
    gamma: float = 1.0               # episodes are at most K steps; no discounting
    lam: float = 0.9
    clip: float = 0.2
    lr: float = 3e-3
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5


@dataclass
class Transition:
    obs: Observation
    action: Action
    reward: float
    advantage: float = 0.0
    ret: float = 0.0


def collect(policy: RangePolicy, env: RangeEnv, generator: torch.Generator, cfg: PPOConfig) -> List[Transition]:
    """One episode with the current policy, with advantages and returns filled in."""
    steps: List[Transition] = []
    obs = env.reset()
    while not env.done:
        action = policy.act(obs, generator)
        nxt, reward, _done = env.step(action.moves, action.stop)
        steps.append(Transition(obs, action, reward))
        obs = nxt
    gae, next_value = 0.0, 0.0                       # the episode always terminates: no bootstrap
    for tr in reversed(steps):
        delta = tr.reward + cfg.gamma * next_value - tr.action.value
        gae = delta + cfg.gamma * cfg.lam * gae
        tr.advantage, tr.ret = gae, gae + tr.action.value
        next_value = tr.action.value
    return steps


def update(policy: RangePolicy, optimizer: torch.optim.Optimizer, batch: Sequence[Transition],
           cfg: PPOConfig) -> Dict[str, float]:
    adv = np.array([t.advantage for t in batch], dtype=np.float32)
    if len(adv) > 1:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    stats = {}
    for _ in range(cfg.epochs):
        policy_loss, value_loss, entropy = [], [], []
        for tr, a in zip(batch, adv):
            logp, ent, value = policy.evaluate(tr.obs, tr.action)
            ratio = torch.exp(logp - tr.action.logp)
            policy_loss.append(-torch.min(ratio * float(a), torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * float(a)))
            value_loss.append((value - tr.ret) ** 2)
            entropy.append(ent)
        pl, vl, en = torch.stack(policy_loss).mean(), torch.stack(value_loss).mean(), torch.stack(entropy).mean()
        loss = pl + cfg.value_coef * vl - cfg.entropy_coef * en
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
        optimizer.step()
        stats = {"policy_loss": float(pl), "value_loss": float(vl), "entropy": float(en)}
    policy.updates += 1
    return stats


def train(policy: RangePolicy, make_envs: Sequence[Callable[[], RangeEnv]], cfg: PPOConfig = PPOConfig(),
          seed: int = 0) -> List[Dict[str, float]]:
    """Update ``policy`` in place on fresh episodes of the given refinements; returns one row per cycle."""
    if not make_envs:
        return []
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    log, turn = [], 0
    for it in range(cfg.iterations):
        batch: List[Transition] = []
        returns, rollouts, lengths = [], 0, []
        for _ in range(cfg.episodes):
            env = make_envs[turn % len(make_envs)]()
            turn += 1
            steps = collect(policy, env, generator, cfg)
            batch.extend(steps)
            returns.append(sum(t.reward for t in steps))
            lengths.append(len(steps))
            rollouts += env.rollouts
        row = {"iteration": it, "episodes": cfg.episodes, "mean_return": float(np.mean(returns)),
               "mean_steps": float(np.mean(lengths)), "rollouts": rollouts}
        if batch:
            row.update(update(policy, optimizer, batch, cfg))
        log.append(row)
    return log
