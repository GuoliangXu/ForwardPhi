"""
Myopic greedy Value-of-Information agent.

At each step, queries the unobserved variable that maximizes
expected one-step entropy reduction in the target posterior.
This is the classical Pathfinder-style baseline.
"""

from __future__ import annotations
from typing import Optional

from .base import BaseAgent
from saci.inference.info_gain import expected_info_gain_query


class GreedyVOIAgent(BaseAgent):
    name = "greedy_voi"

    def select_query(
        self, observations: dict[str, int], remaining_budget: int
    ) -> Optional[str]:
        candidates = [v for v in sorted(self.bn.observable) if v not in observations]
        if not candidates:
            return None
        best, best_ig = None, -1.0
        for c in candidates:
            ig = expected_info_gain_query(self.bn, observations, c)
            if ig > best_ig:
                best, best_ig = c, ig
        return best
