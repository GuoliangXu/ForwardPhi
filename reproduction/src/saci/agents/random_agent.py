"""Uniform random selection among the remaining features."""

from __future__ import annotations
from typing import Optional

from .base import BaseAgent


class RandomAgent(BaseAgent):
    name = "random"

    def select_query(
        self, observations: dict[str, int], remaining_budget: int
    ) -> Optional[str]:
        candidates = [v for v in sorted(self.bn.observable) if v not in observations]
        if not candidates:
            return None
        return self.rng.choice(candidates)
