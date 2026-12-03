"""Evaluation helpers for fixed-budget acquisition agents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .agents import AcquisitionAgent, run_episode
from .bn import DiscreteBN


@dataclass
class EvaluationSummary:
    benchmark: str
    method: str
    seed: int
    trials: int
    accuracy: float


def evaluate_agent(
    *,
    benchmark: str,
    bn_factory: Callable[[int], DiscreteBN],
    agent_factory: Callable[[], AcquisitionAgent],
    budget: int,
    seed: int,
    trials: int,
) -> EvaluationSummary:
    rng = np.random.default_rng(seed)
    bn = bn_factory(seed)
    correct = 0
    for trial in range(int(trials)):
        bn.seed(seed * 1_000_003 + trial)
        agent_rng = np.random.default_rng(seed * 3_000_017 + trial)
        result = run_episode(bn, agent_factory(), budget, agent_rng)
        correct += int(result.correct)
    return EvaluationSummary(
        benchmark=benchmark,
        method=agent_factory().__class__.__name__,
        seed=seed,
        trials=int(trials),
        accuracy=float(correct / max(int(trials), 1)),
    )
