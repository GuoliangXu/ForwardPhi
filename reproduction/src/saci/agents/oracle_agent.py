"""Exhaustive query planning for small networks."""

from __future__ import annotations
from typing import Optional

import numpy as np

from .base import BaseAgent
from saci.inference.info_gain import entropy


class OracleAgent(BaseAgent):
    """Brute-force optimal non-myopic policy via enumeration of all
    query orderings of length ≤ budget. Use only on small BNs (≤ 8 nodes).
    """

    name = "oracle"

    def select_query(
        self, observations: dict[str, int], remaining_budget: int
    ) -> Optional[str]:
        candidates = [v for v in self.bn.observable if v not in observations]
        if not candidates:
            return None
        # Try every first action; for each, evaluate expected min-entropy
        # over the remainder (recursively) under best continuation.
        best, best_val = None, -np.inf
        for c in candidates:
            val = self._eval_first(observations, c, remaining_budget)
            if val > best_val:
                best, best_val = c, val
        return best

    def _eval_first(self, obs, first_q, depth):
        """Expected reward (-entropy) if we query `first_q` next, then
        play optimally for `depth-1` more steps.

        Cardinality-aware: iterates over all values of first_q, not just {0, 1}.
        """
        marg = self.bn.evidence_marginal(first_q, obs)
        val = 0.0
        for v in range(len(marg)):
            if marg[v] < 1e-12:
                continue
            new_obs = {**obs, first_q: v}
            if depth - 1 == 0:
                post = self.bn.posterior(new_obs)
                val += marg[v] * (-entropy(post))
            else:
                # Optimal continuation = max over remaining queries
                cands = [u for u in self.bn.observable if u not in new_obs]
                if not cands:
                    post = self.bn.posterior(new_obs)
                    val += marg[v] * (-entropy(post))
                    continue
                best = -np.inf
                for c2 in cands:
                    sub = self._eval_first(new_obs, c2, depth - 1)
                    if sub > best:
                        best = sub
                val += marg[v] * best
        return val
