"""Information-gain and Forward Shapley acquisition scores."""

from __future__ import annotations

import math
from itertools import combinations
from typing import Callable, Iterable

import numpy as np

from .bn import DiscreteBN

EvidenceItem = tuple[str, int]


def entropy_bits(probs: np.ndarray) -> float:
    probs = np.asarray(probs, dtype=float)
    probs = probs[probs > 0]
    if probs.size == 0:
        return 0.0
    return float(-(probs * np.log2(probs)).sum())


def expected_information_gain(
    bn: DiscreteBN,
    observations: dict[str, int],
    query: str,
) -> float:
    before = entropy_bits(bn.posterior(observations))
    marginal = bn.evidence_marginal(query, observations)
    after = 0.0
    for value, prob in enumerate(marginal):
        if prob <= 1e-12:
            continue
        after += float(prob) * entropy_bits(bn.posterior({**observations, query: value}))
    return float(before - after)


def conditional_kl_utility(
    bn: DiscreteBN,
    base_observations: dict[str, int],
    evidence: Iterable[EvidenceItem],
) -> float:
    prior = np.asarray(bn.posterior(base_observations), dtype=float)
    posterior = np.asarray(bn.posterior({**base_observations, **dict(evidence)}), dtype=float)
    mask = posterior > 0
    return float(np.sum(posterior[mask] * np.log2(posterior[mask] / np.maximum(prior[mask], 1e-12))))


def shapley_values(
    players: list[EvidenceItem],
    utility_fn: Callable[[tuple[EvidenceItem, ...]], float],
) -> np.ndarray:
    """Exact Shapley values for a small realized evidence game."""
    n = len(players)
    if n == 0:
        return np.zeros(0, dtype=float)
    values: dict[frozenset[int], float] = {}

    def value(indices: frozenset[int]) -> float:
        cached = values.get(indices)
        if cached is not None:
            return cached
        result = float(utility_fn(tuple(players[i] for i in sorted(indices))))
        values[indices] = result
        return result

    phi = np.zeros(n, dtype=float)
    denom = math.factorial(n)
    all_indices = set(range(n))
    for i in range(n):
        others = sorted(all_indices - {i})
        for r in range(n):
            weight = math.factorial(r) * math.factorial(n - r - 1) / denom
            for combo in combinations(others, r):
                coalition = frozenset(combo)
                phi[i] += weight * (value(coalition | {i}) - value(coalition))
    return phi


def _sample_value(
    bn: DiscreteBN,
    variable: str,
    observations: dict[str, int],
    rng: np.random.Generator,
) -> int:
    probs = bn.evidence_marginal(variable, observations)
    probs = probs / max(float(probs.sum()), 1e-12)
    return int(rng.choice(len(probs), p=probs))


def _residual_for_completion(
    bn: DiscreteBN,
    base_observations: dict[str, int],
    completion: list[EvidenceItem],
) -> float:
    if not completion:
        return 0.0

    def utility(subset: tuple[EvidenceItem, ...]) -> float:
        return conditional_kl_utility(bn, base_observations, subset)

    phi = shapley_values(completion, utility)
    singleton = conditional_kl_utility(bn, base_observations, (completion[0],))
    return max(float(phi[0]) - singleton, 0.0)


def forward_shapley_residual_score(
    bn: DiscreteBN,
    observations: dict[str, int],
    action: str,
    remaining_budget: int,
    rng: np.random.Generator,
    *,
    n_rollouts: int = 16,
    exhaustive_sets_max: int = 64,
    aggregation: str = "max",
) -> float:
    """Belief-conditional budget-truncated Forward Shapley residual.

    The score is computed before observing the action value.  It asks how much
    residual Shapley contribution the candidate action can receive inside
    budget-feasible future evidence completions.
    """
    if aggregation not in {"max", "mean"}:
        raise ValueError("aggregation must be 'max' or 'mean'")
    slots = max(int(remaining_budget) - 1, 0)
    future_candidates = sorted(v for v in bn.observable if v not in observations and v != action)
    value_probs = bn.evidence_marginal(action, observations)
    value_probs = value_probs / max(float(value_probs.sum()), 1e-12)

    if slots <= 0:
        future_sets: list[tuple[str, ...]] | None = [tuple()]
    else:
        local_slots = min(slots, len(future_candidates))
        count = 0
        future_sets = []
        for combo in combinations(future_candidates, local_slots):
            future_sets.append(combo)
            count += 1
            if count > exhaustive_sets_max:
                future_sets = None
                break

    def completion_for(action_value: int, future_vars: tuple[str, ...]) -> list[EvidenceItem]:
        out: list[EvidenceItem] = [(action, int(action_value))]
        running = {**observations, action: int(action_value)}
        for var in future_vars:
            value = _sample_value(bn, var, running, rng)
            running[var] = value
            out.append((var, value))
        return out

    weighted_scores: list[float] = []
    if future_sets is not None:
        for action_value, prob in enumerate(value_probs):
            if prob <= 1e-12:
                continue
            scores = [
                _residual_for_completion(bn, observations, completion_for(action_value, future_vars))
                for future_vars in future_sets
            ]
            value_score = max(scores) if aggregation == "max" else float(np.mean(scores))
            weighted_scores.append(float(prob) * value_score)
        return float(sum(weighted_scores))

    sampled_scores = []
    for _ in range(max(int(n_rollouts), 1)):
        action_value = int(rng.choice(len(value_probs), p=value_probs))
        if slots > 0 and future_candidates:
            future_vars = tuple(
                rng.choice(
                    future_candidates,
                    size=min(slots, len(future_candidates)),
                    replace=False,
                ).tolist()
            )
        else:
            future_vars = tuple()
        sampled_scores.append(_residual_for_completion(bn, observations, completion_for(action_value, future_vars)))
    return float(max(sampled_scores) if aggregation == "max" else np.mean(sampled_scores))
