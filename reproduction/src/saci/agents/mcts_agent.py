"""Monte Carlo tree search over query plans."""

from __future__ import annotations
from typing import Optional

import numpy as np

from .base import BaseAgent
from saci.inference.info_gain import entropy


class MCTSAgent(BaseAgent):
    name = "mcts"

    def __init__(
        self, bn, budget, seed: int = 0, n_simulations: int = 20, c_puct: float = 1.4
    ):
        super().__init__(bn, budget, seed)
        self.n_simulations = n_simulations
        self.c_puct = c_puct

    def _simulate(
        self,
        observations: dict[str, int],
        depth_left: int,
    ) -> float:
        """
        Estimate value (= -final entropy) by random-rollout from observations.
        Higher value = lower posterior entropy = more confident diagnosis.
        """
        if depth_left == 0:
            post = self.bn.posterior(observations)
            return -entropy(post)
        candidates = [v for v in self.bn.observable if v not in observations]
        if not candidates:
            post = self.bn.posterior(observations)
            return -entropy(post)
        # Random query, sample its outcome from current posterior
        q = self.rng.choice(candidates)
        marg = self.bn.evidence_marginal(q, observations)
        v = int(self.rng.choice(len(marg), p=marg))
        new_obs = {**observations, q: v}
        return self._simulate(new_obs, depth_left - 1)

    def select_query(
        self, observations: dict[str, int], remaining_budget: int
    ) -> Optional[str]:
        candidates = [v for v in self.bn.observable if v not in observations]
        if not candidates:
            return None
        n_q = len(candidates)
        # For each first-action, run a few rollouts and average
        values = np.zeros(n_q)
        rollouts_per_action = max(self.n_simulations // n_q, 5)
        for i, c in enumerate(candidates):
            marg = self.bn.evidence_marginal(c, observations)
            vals = []
            for _ in range(rollouts_per_action):
                v = int(self.rng.choice(len(marg), p=marg))
                new_obs = {**observations, c: v}
                vals.append(self._simulate(new_obs, remaining_budget - 1))
            values[i] = float(np.mean(vals))
        return candidates[int(np.argmax(values))]
