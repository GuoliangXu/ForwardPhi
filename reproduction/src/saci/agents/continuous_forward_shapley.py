"""Reference Forward-Phi scorer for continuous learned generative models."""

from __future__ import annotations

import math
from itertools import combinations
from typing import Iterable

import numpy as np

from saci.inference.info_gain import entropy

from .base import BaseAgent


def _powerset_without(
    variables: tuple[str, ...],
    excluded: str,
):
    others = tuple(variable for variable in variables if variable != excluded)
    for size in range(len(others) + 1):
        yield from combinations(others, size)


def _shapley_contribution(
    action: str,
    coalition: tuple[str, ...],
    utility,
) -> float:
    if action not in coalition:
        raise ValueError("action must belong to coalition")
    size = len(coalition)
    denominator = math.factorial(size)
    value = 0.0
    for predecessor in _powerset_without(coalition, action):
        predecessor = tuple(sorted(predecessor))
        weight = (
            math.factorial(len(predecessor))
            * math.factorial(size - len(predecessor) - 1)
            / denominator
        )
        with_action = tuple(sorted((*predecessor, action)))
        value += weight * (utility(with_action) - utility(predecessor))
    return float(value)


def _sampled_shapley_contribution(
    action: str,
    coalition: tuple[str, ...],
    utility,
    *,
    rng: np.random.Generator,
    n_samples: int,
) -> float:
    contributions = []
    for _ in range(n_samples):
        permutation = list(rng.permutation(coalition))
        action_position = permutation.index(action)
        predecessor = tuple(sorted(permutation[:action_position]))
        with_action = tuple(sorted((*predecessor, action)))
        contributions.append(utility(with_action) - utility(predecessor))
    return float(np.mean(contributions))


class ContinuousUtilityMixin:
    def __init__(self, *args, value_samples: int = 64, **kwargs):
        super().__init__(*args, **kwargs)
        self.value_samples = int(value_samples)
        if self.value_samples <= 0:
            raise ValueError("value_samples must be positive")
        self._state_utility_cache: dict[tuple[str, ...], float] = {}
        self._state_cache_key: tuple[tuple[str, float], ...] | None = None
        self._state_sample_variables: tuple[str, ...] = tuple()
        self._state_samples = np.zeros((self.value_samples, 0), dtype=float)

    def _reset_utility_cache(
        self,
        observations: dict[str, float],
    ) -> None:
        key = tuple(
            sorted((name, float(value)) for name, value in observations.items())
        )
        if key != self._state_cache_key:
            self._state_cache_key = key
            self._state_utility_cache = {(): 0.0}
            self._state_sample_variables = tuple(
                sorted(self.bn.observable - observations.keys())
            )
            self._state_samples = self.bn.sample_features(
                observations,
                self._state_sample_variables,
                n_samples=self.value_samples,
                rng=self.rng,
            )

    def _utility(
        self,
        observations: dict[str, float],
        variables: Iterable[str],
    ) -> float:
        self._reset_utility_cache(observations)
        variables = tuple(sorted(set(variables)))
        cached = self._state_utility_cache.get(variables)
        if cached is not None:
            return cached
        before = entropy(self.bn.posterior(observations))
        positions = [
            self._state_sample_variables.index(variable) for variable in variables
        ]
        samples = self._state_samples[:, positions]
        if hasattr(self.bn, "posterior_batch"):
            posterior = self.bn.posterior_batch(observations, variables, samples)
            positive = np.where(posterior > 0.0, posterior, 1.0)
            after = -np.sum(
                np.where(
                    posterior > 0.0,
                    posterior * np.log2(positive),
                    0.0,
                ),
                axis=1,
            )
            expected_after = float(np.mean(after))
        else:
            after = 0.0
            for row in samples:
                completed = {
                    **observations,
                    **{
                        variable: float(value)
                        for variable, value in zip(variables, row)
                    },
                }
                after += entropy(self.bn.posterior(completed))
            expected_after = after / len(samples)
        value = max(before - expected_after, 0.0)
        self._state_utility_cache[variables] = float(value)
        return float(value)


class ContinuousGreedyVOIAgent(ContinuousUtilityMixin, BaseAgent):
    name = "greedy_voi"

    def select_query(
        self,
        observations: dict[str, float],
        remaining_budget: int,
    ) -> str | None:
        del remaining_budget
        candidates = sorted(self.bn.observable - observations.keys())
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda action: self._utility(observations, (action,)),
        )


class ContinuousForwardShapleyAgent(ContinuousUtilityMixin, BaseAgent):
    """Paper-definition Forward-Phi over expected set utility U_t."""

    name = "forward_phi"

    def __init__(
        self,
        *args,
        score_variant: str = "residual",
        max_completion_sets: int = 0,
        shapley_samples: int = 0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if score_variant not in {"raw", "residual"}:
            raise ValueError("score_variant must be raw or residual")
        self.score_variant = score_variant
        self.max_completion_sets = int(max_completion_sets)
        self.shapley_samples = int(shapley_samples)

    def _completion_sets(
        self,
        action: str,
        candidates: list[str],
        slots: int,
    ) -> list[tuple[str, ...]]:
        others = [candidate for candidate in candidates if candidate != action]
        max_size = min(max(int(slots), 0), len(others))
        counts = [math.comb(len(others), size) for size in range(max_size + 1)]
        total = sum(counts)
        if self.max_completion_sets <= 0 or total <= self.max_completion_sets:
            return [
                completion
                for size in range(max_size + 1)
                for completion in combinations(others, size)
            ]

        cap = self.max_completion_sets
        quotas = [0] * (max_size + 1)
        if cap >= len(quotas):
            quotas = [1] * len(quotas)
        else:
            selected_sizes = (
                [max_size]
                if cap == 1
                else np.linspace(0, max_size, cap, dtype=int).tolist()
            )
            for size in selected_sizes:
                quotas[int(size)] = 1

        remaining = cap - sum(quotas)
        while remaining > 0:
            capacities = np.asarray(
                [count - quota for count, quota in zip(counts, quotas)],
                dtype=float,
            )
            if capacities.sum() <= 0:
                break
            probabilities = capacities / capacities.sum()
            size = int(
                self.rng.choice(
                    len(quotas),
                    p=probabilities,
                )
            )
            quotas[size] += 1
            remaining -= 1

        completions: list[tuple[str, ...]] = []
        for size, quota in enumerate(quotas):
            if quota <= 0:
                continue
            if quota >= counts[size]:
                completions.extend(combinations(others, size))
                continue
            sampled: set[tuple[str, ...]] = set()
            while len(sampled) < quota:
                subset = tuple(
                    sorted(
                        self.rng.choice(
                            others,
                            size=size,
                            replace=False,
                        ).tolist()
                    )
                )
                sampled.add(subset)
            completions.extend(sorted(sampled))
        return completions

    def select_query(
        self,
        observations: dict[str, float],
        remaining_budget: int,
    ) -> str | None:
        candidates = sorted(self.bn.observable - observations.keys())
        if not candidates:
            return None
        slots = max(int(remaining_budget) - 1, 0)

        def utility(variables: tuple[str, ...]) -> float:
            return self._utility(observations, variables)

        best_action = None
        best_score = -float("inf")
        for action in candidates:
            singleton = utility((action,))
            completion_scores = []
            for completion in self._completion_sets(action, candidates, slots):
                coalition = tuple(sorted((action, *completion)))
                if self.shapley_samples > 0:
                    phi = _sampled_shapley_contribution(
                        action,
                        coalition,
                        utility,
                        rng=self.rng,
                        n_samples=self.shapley_samples,
                    )
                else:
                    phi = _shapley_contribution(action, coalition, utility)
                if self.score_variant == "raw":
                    completion_scores.append(phi)
                else:
                    completion_scores.append(max(phi - singleton, 0.0))
            forward = max(completion_scores) if completion_scores else 0.0
            score = forward if self.score_variant == "raw" else singleton + forward
            if score > best_score:
                best_action = action
                best_score = score
        return best_action
