"""Exact Forward Shapley action scores for a fixed evidence state."""

from collections.abc import Callable, Hashable, Iterable
from itertools import combinations
from math import comb, fsum, isfinite
from typing import TypeVar

Action = TypeVar("Action", bound=Hashable)


def forward_scores(
    candidates: Iterable[Action],
    remaining_budget: int,
    utility: Callable[[frozenset[Action]], float],
) -> dict[Action, float]:
    """Score unobserved actions before revealing their values (paper, Section 3.2).

    utility(S) is the expected information in S given the current observations,
    in bits. Its value at the empty set is zero. The budget counts the next
    query as well as any later queries. No actions are scored at zero budget.
    """
    if remaining_budget < 0:
        raise ValueError("remaining_budget must be nonnegative")
    actions = tuple(candidates)
    if len(set(actions)) != len(actions):
        raise ValueError("candidates must contain distinct actions")
    if not remaining_budget or not actions:
        return {}

    values: dict[frozenset[Action], float] = {frozenset(): 0.0}
    best = dict.fromkeys(actions, float("-inf"))
    # Visit smaller sets first so every proper subset already has a utility.
    for size in range(1, min(remaining_budget, len(actions)) + 1):
        for group in combinations(actions, size):
            members = frozenset(group)
            values[members] = float(utility(members))
            if not isfinite(values[members]):
                raise ValueError("utility must return a finite value")
            for action in group:
                others = tuple(item for item in group if item != action)
                # In a random order, each possible predecessor count is equally likely.
                credit = fsum(
                    (values[prior.union((action,))] - values[prior])
                    / (size * comb(size - 1, k))
                    for k in range(size)
                    for prior in map(frozenset, combinations(others, k))
                )
                best[action] = max(best[action], credit)
    return best
