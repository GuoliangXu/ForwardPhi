"""
Information-theoretic primitives for SACI:
- entropy of a discrete distribution
- one-step information gain (myopic VOI) for a candidate query
- expected_info_gain_query: marginalize over query outcomes
"""

from __future__ import annotations
import numpy as np

from saci.envs.synthetic_bn import BinaryBN


def entropy(p: np.ndarray, base: float = 2.0) -> float:
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * (np.log(p) / np.log(base))).sum())


def info_gain_one_step(
    bn, observations: dict[str, int], query: str
) -> tuple[float, np.ndarray]:
    """
    Compute one-step (myopic) information gain for querying `query` after
    seeing `observations`.

    Returns (IG, P(query | observations))
    where IG = H(target | observations) - E_v[H(target | observations + (query=v))]

    Works on both BinaryBN and CategoricalBN — cardinality is inferred from
    the marginal distribution length.
    """
    target_post_before = bn.posterior(observations)
    H_before = entropy(target_post_before)

    # P(query | observations) — length = cardinality of `query`
    q_marg = bn.evidence_marginal(query, observations)

    H_after_expected = 0.0
    for v in range(len(q_marg)):
        if q_marg[v] <= 1e-12:
            continue
        new_obs = {**observations, query: v}
        post_after = bn.posterior(new_obs)
        H_after_expected += q_marg[v] * entropy(post_after)
    return float(H_before - H_after_expected), q_marg


def expected_info_gain_query(
    bn: BinaryBN, observations: dict[str, int], query: str
) -> float:
    """Convenience wrapper returning only IG."""
    ig, _ = info_gain_one_step(bn, observations, query)
    return ig
