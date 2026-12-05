"""The range policy psi: one network for every primitive.

The policy is factorized over arguments so that it applies to a primitive it
has never seen, with any number of arguments.  Each argument is encoded from
its own features (where its range sits in the envelope, where in the range
rollouts failed), an embedding of its unit, and the features shared by the
whole box; the encodings are pooled, and each argument's move is read from its
own encoding together with the pool.  Stopping and the value are read from the
pool.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from relay.range.env import ARG_FEATURES, GLOBAL_FEATURES, N_MOVES, UNITS, Observation, RangeEnv, RangeResult


STOP_BIAS = -2.0


@dataclass
class Action:
    moves: List[int]
    stop: bool
    logp: float = 0.0
    value: float = 0.0


class RangePolicy(nn.Module):
    def __init__(self, hidden: int = 64, unit_dim: int = 8, seed: int = 0) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.hidden = hidden
        self.unit = nn.Embedding(len(UNITS) + 1, unit_dim)
        self.encode = nn.Sequential(nn.Linear(ARG_FEATURES + unit_dim + GLOBAL_FEATURES, hidden), nn.Tanh(),
                                    nn.Linear(hidden, hidden), nn.Tanh())
        self.move = nn.Linear(2 * hidden, N_MOVES)
        self.head = nn.Sequential(nn.Linear(hidden + GLOBAL_FEATURES, hidden), nn.Tanh())
        self.stop = nn.Linear(hidden, 1)
        self.value = nn.Linear(hidden, 1)
        for p in self.parameters():                       # reproducible start, independent of global RNG state
            with torch.no_grad():
                p.copy_(torch.randn(p.shape, generator=generator) * (0.3 / max(1.0, p.shape[-1] ** 0.5)))
        with torch.no_grad():
            self.stop.bias.fill_(STOP_BIAS)               # an untrained policy mostly keeps exploring
        self.updates = 0                                  # PPO updates applied so far

    def forward(self, obs: Observation) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(move logits [d, 9], stop logit [], value [])``."""
        g = torch.as_tensor(obs.globals, dtype=torch.float32)
        d = len(obs.units)
        if d == 0:
            pooled = torch.zeros(self.hidden)
            moves = torch.zeros(0, N_MOVES)
        else:
            x = torch.cat([torch.as_tensor(obs.args, dtype=torch.float32),
                           self.unit(torch.as_tensor(obs.units, dtype=torch.long)), g.expand(d, -1)], dim=1)
            h = self.encode(x)
            pooled = h.mean(dim=0)
            moves = self.move(torch.cat([h, pooled.expand(d, -1)], dim=1))
        top = self.head(torch.cat([pooled, g]))
        return moves, self.stop(top).squeeze(-1), self.value(top).squeeze(-1)

    def act(self, obs: Observation, generator: Optional[torch.Generator] = None, greedy: bool = False) -> Action:
        with torch.no_grad():
            moves, stop, value = self.forward(obs)
            p_stop = torch.sigmoid(stop)
            if greedy:
                halt = bool(p_stop > 0.5)
                picks = moves.argmax(dim=1)
            else:
                halt = bool(torch.rand((), generator=generator) < p_stop)
                picks = (torch.multinomial(torch.softmax(moves, dim=1), 1, generator=generator).squeeze(1)
                         if len(moves) else torch.zeros(0, dtype=torch.long))
            logp = torch.log(p_stop if halt else 1.0 - p_stop + 1e-12)
            if not halt and len(moves):
                logp = logp + torch.log_softmax(moves, dim=1).gather(1, picks[:, None]).sum()
        return Action([int(i) for i in picks], halt, float(logp), float(value))

    def evaluate(self, obs: Observation, action: Action) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(log-probability of the action, entropy, value)`` with gradients."""
        moves, stop, value = self.forward(obs)
        p_stop = torch.sigmoid(stop).clamp(1e-6, 1 - 1e-6)
        entropy = -(p_stop * torch.log(p_stop) + (1 - p_stop) * torch.log(1 - p_stop))
        if action.stop:
            return torch.log(p_stop), entropy, value
        logp = torch.log(1 - p_stop)
        if len(moves):
            logs = torch.log_softmax(moves, dim=1)
            picks = torch.as_tensor(action.moves, dtype=torch.long)
            logp = logp + logs.gather(1, picks[:, None]).sum()
            entropy = entropy + -(logs.exp() * logs).sum()
        return logp, entropy, value

    # -- persistence -----------------------------------------------------------------
    def save(self, path: Path) -> None:
        torch.save({"state": self.state_dict(), "hidden": self.hidden, "updates": self.updates}, path)

    @classmethod
    def load(cls, path: Path) -> "RangePolicy":
        blob = torch.load(path, map_location="cpu", weights_only=True)
        policy = cls(hidden=int(blob["hidden"]))
        policy.load_state_dict(blob["state"])
        policy.updates = int(blob.get("updates", 0))
        return policy

    def clone(self) -> "RangePolicy":
        twin = RangePolicy(hidden=self.hidden)
        twin.load_state_dict(self.state_dict())
        twin.updates = self.updates
        return twin


def refine(policy: RangePolicy, env: RangeEnv, seed: int = 0, greedy: bool = False) -> RangeResult:
    """Run the policy on one refinement, without training it (as within a round)."""
    generator = torch.Generator().manual_seed(seed)
    obs = env.reset()
    while not env.done:
        action = policy.act(obs, generator, greedy)
        obs, _reward, _done = env.step(action.moves, action.stop)
    return env.result()
