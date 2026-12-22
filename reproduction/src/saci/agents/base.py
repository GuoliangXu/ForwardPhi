"""Base agent interface."""

from __future__ import annotations
from typing import Optional

import numpy as np

from saci.envs.synthetic_bn import BinaryBN


class BaseAgent:
    name: str = "base"

    def __init__(self, bn: BinaryBN, budget: int, seed: int = 0):
        self.bn = bn
        self.budget = budget
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def select_query(
        self, observations: dict[str, int], remaining_budget: int
    ) -> Optional[str]:
        """Return name of node to query next, or None to commit."""
        raise NotImplementedError

    def commit(self, observations: dict[str, int]) -> int:
        """Commit a final diagnosis (target value 0 or 1) given observations."""
        post = self.bn.posterior(observations)
        return int(np.argmax(post))

    def run_episode(self, true_state: dict[str, int]) -> dict:
        """
        Run one episode against the BN. true_state contains the ground-truth
        joint sample (already drawn). Agent queries observable nodes and
        must commit before budget runs out.
        Returns dict with: queries, observations, predicted, gold, correct.
        """
        observations: dict[str, int] = {}
        queries: list[str] = []
        for step in range(self.budget):
            remaining = self.budget - step
            q = self.select_query(observations, remaining_budget=remaining)
            if q is None or q not in self.bn.observable or q in observations:
                break
            queries.append(q)
            observations[q] = true_state[q]
        pred = self.commit(observations)
        gold = true_state[self.bn.target]
        return dict(
            agent=self.name,
            queries=queries,
            observations=observations,
            predicted=pred,
            gold=gold,
            correct=int(pred == gold),
            n_queries=len(queries),
            posterior=self.bn.posterior(observations).tolist(),
        )
