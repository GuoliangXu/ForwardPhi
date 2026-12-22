"""Score each query using the current posterior and possible future observations."""

from __future__ import annotations

import math
from itertools import combinations
from typing import Optional

import numpy as np

from .base import BaseAgent
from saci.algorithms.shapley_grpo import (
    conditional_kl_evidence_utility,
    shapley_evidence_credits_for_utility,
)
from saci.inference.info_gain import expected_info_gain_query


EvidenceItem = tuple[str, int]


def _budget_feasible_variable_sets(
    candidates: list[str],
    slots: int,
    exhaustive_sets_max: int,
) -> list[tuple[str, ...]] | None:
    max_size = min(max(int(slots), 0), len(candidates))
    n_sets = sum(math.comb(len(candidates), size) for size in range(max_size + 1))
    if exhaustive_sets_max <= 0 or n_sets > exhaustive_sets_max:
        return None
    return [
        subset
        for size in range(max_size + 1)
        for subset in combinations(candidates, size)
    ]


def _sample_budget_feasible_variable_sets(
    candidates: list[str],
    slots: int,
    n_samples: int,
    rng,
) -> list[tuple[str, ...]]:
    max_size = min(max(int(slots), 0), len(candidates))
    if max_size <= 0:
        return [tuple()]

    sizes = list(range(max_size + 1))
    target = max(int(n_samples), len(sizes), 1)
    sampled_sizes = list(sizes)
    remaining = target - len(sampled_sizes)
    if remaining > 0:
        counts = np.asarray(
            [math.comb(len(candidates), size) for size in sizes],
            dtype=float,
        )
        counts /= counts.sum()
        sampled_sizes.extend(
            int(size)
            for size in rng.choice(
                sizes,
                size=remaining,
                replace=True,
                p=counts,
            )
        )

    sampled_sets: list[tuple[str, ...]] = []
    for size in sampled_sizes:
        if size == 0:
            sampled_sets.append(tuple())
            continue
        sampled_sets.append(
            tuple(
                sorted(
                    rng.choice(
                        candidates,
                        size=size,
                        replace=False,
                    ).tolist()
                )
            )
        )
    return sampled_sets


def _cardinality(bn, variable: str) -> int:
    if hasattr(bn, "cardinalities"):
        return int(bn.cardinalities[variable])
    return 2


def _sample_value(bn, variable: str, observations: dict[str, int], rng) -> int:
    probs = np.asarray(bn.evidence_marginal(variable, observations), dtype=float)
    probs = probs / max(float(probs.sum()), 1e-12)
    return int(rng.choice(len(probs), p=probs))


def _action_residual_for_completion(
    bn,
    base_observations: dict[str, int],
    completion: list[EvidenceItem],
    *,
    eps: float = 1e-8,
) -> float:
    """Residual credit for the first evidence item in a completed suffix."""
    if not completion:
        return 0.0

    def utility_fn(_bn, subset, _base=base_observations):
        return conditional_kl_evidence_utility(_bn, _base, tuple(subset))

    phi = shapley_evidence_credits_for_utility(
        bn,
        completion,
        utility_fn=utility_fn,
        scale=1.0,
    )
    singleton = np.array(
        [
            conditional_kl_evidence_utility(bn, base_observations, (item,))
            for item in completion
        ],
        dtype=float,
    )
    total = conditional_kl_evidence_utility(
        bn,
        base_observations,
        tuple(completion),
    )
    gate = max(total - float(singleton.sum()), 0.0) / max(total, eps)
    return float(gate * max(float(phi[0]) - float(singleton[0]), 0.0))


def forward_shapley_residual_score(
    bn,
    observations: dict[str, int],
    action: str,
    remaining_budget: int,
    rng,
    *,
    n_rollouts: int = 16,
    exhaustive_sets_max: int = 64,
    future_aggregation: str = "max",
) -> float:
    """Expected forward Shapley-derived residual for a state-action pair.

    The score is computed before observing the action value.  It estimates the
    expected residual credit that the chosen action would receive in a
    budget-feasible completion under the current SCM posterior.
    """
    if future_aggregation not in {"mean", "max"}:
        raise ValueError("future_aggregation must be 'mean' or 'max'")

    slots = max(remaining_budget - 1, 0)
    candidates = [
        v for v in sorted(bn.observable) if v not in observations and v != action
    ]

    def sample_completion_values(
        action_item: EvidenceItem,
        future_vars: tuple[str, ...],
    ) -> list[EvidenceItem]:
        completion = [action_item]
        running_obs = {**observations, action_item[0]: action_item[1]}
        for var in future_vars:
            value = _sample_value(bn, var, running_obs, rng)
            completion.append((var, value))
            running_obs[var] = value
        return completion

    fixed_sets = _budget_feasible_variable_sets(
        candidates,
        slots,
        exhaustive_sets_max,
    )
    value_probs = np.asarray(bn.evidence_marginal(action, observations), dtype=float)
    value_probs = value_probs / max(float(value_probs.sum()), 1e-12)

    if fixed_sets is not None:
        weighted_scores = []
        for value, p_value in enumerate(value_probs):
            if p_value <= 1e-12:
                continue
            value_scores = []
            for future_vars in fixed_sets:
                completion = sample_completion_values((action, int(value)), future_vars)
                value_scores.append(
                    _action_residual_for_completion(
                        bn,
                        observations,
                        completion,
                    )
                )
            if value_scores:
                if future_aggregation == "max":
                    weighted_scores.append(float(p_value) * max(value_scores))
                else:
                    weighted_scores.append(
                        float(p_value) * float(np.mean(value_scores))
                    )
        return float(sum(weighted_scores))

    sampled_sets = _sample_budget_feasible_variable_sets(
        candidates,
        slots,
        n_rollouts,
        rng,
    )
    scores = []
    for future_vars in sampled_sets:
        value = int(rng.choice(len(value_probs), p=value_probs))
        completion = sample_completion_values((action, value), future_vars)
        scores.append(
            _action_residual_for_completion(
                bn,
                observations,
                completion,
            )
        )
    if not scores:
        return 0.0
    if future_aggregation == "max":
        return float(max(scores))
    return float(np.mean(scores))


class ForwardShapleyVOIAgent(BaseAgent):
    """One-step VOI plus forward Shapley residual action score.

    For each candidate query `a`, the agent estimates

        E[ residual(a, future evidence) | current observations, query a ]

    by sampling the query value and random budget-feasible future evidence
    completions from the SCM. The acquisition score is one-step expected IG
    plus this forward residual, both measured in bits.
    """

    name = "forward_saci_phi"

    def __init__(
        self,
        bn,
        budget: int,
        seed: int = 0,
        n_rollouts: int = 16,
        residual_weight: float = 1.0,
        exhaustive_sets_max: int = 64,
        future_aggregation: str = "max",
        candidate_top_k: int | None = None,
    ):
        super().__init__(bn, budget, seed)
        self.n_rollouts = int(n_rollouts)
        self.residual_weight = float(residual_weight)
        self.exhaustive_sets_max = int(exhaustive_sets_max)
        if future_aggregation not in {"mean", "max"}:
            raise ValueError("future_aggregation must be 'mean' or 'max'")
        self.future_aggregation = future_aggregation
        self.candidate_top_k = candidate_top_k

    def _future_variable_sets(
        self,
        remaining_vars: list[str],
        slots: int,
    ) -> list[tuple[str, ...]] | None:
        return _budget_feasible_variable_sets(
            remaining_vars,
            slots,
            self.exhaustive_sets_max,
        )

    def _sample_completion_values(
        self,
        observations: dict[str, int],
        action_item: EvidenceItem,
        future_vars: tuple[str, ...],
    ) -> list[EvidenceItem]:
        completion = [action_item]
        running_obs = {**observations, action_item[0]: action_item[1]}
        for var in future_vars:
            value = _sample_value(self.bn, var, running_obs, self.rng)
            completion.append((var, value))
            running_obs[var] = value
        return completion

    def _forward_residual_score(
        self,
        observations: dict[str, int],
        action: str,
        remaining_budget: int,
    ) -> float:
        return forward_shapley_residual_score(
            self.bn,
            observations,
            action,
            remaining_budget,
            self.rng,
            n_rollouts=self.n_rollouts,
            exhaustive_sets_max=self.exhaustive_sets_max,
            future_aggregation=self.future_aggregation,
        )

    def select_query(
        self,
        observations: dict[str, int],
        remaining_budget: int,
    ) -> Optional[str]:
        candidates = [v for v in sorted(self.bn.observable) if v not in observations]
        if not candidates:
            return None
        if self.candidate_top_k is not None and self.candidate_top_k > 0:
            candidates = sorted(
                candidates,
                key=lambda v: float(expected_info_gain_query(self.bn, observations, v)),
                reverse=True,
            )[: self.candidate_top_k]

        best = None
        best_score = -float("inf")
        for var in candidates:
            one_step = float(expected_info_gain_query(self.bn, observations, var))
            forward = self._forward_residual_score(
                observations,
                var,
                remaining_budget,
            )
            score = one_step + self.residual_weight * forward
            if score > best_score:
                best = var
                best_score = score
        return best
