from __future__ import annotations

import numpy as np

from forward_saci.agents import ForwardSACIAgent, GreedyVOIAgent, run_episode
from forward_saci.scoring import expected_information_gain, forward_shapley_residual_score
from forward_saci.synthetic import make_pair_probe, make_r4_parity


def test_expected_information_gain_is_nonnegative() -> None:
    bn = make_pair_probe(n_decoys=3, seed=0)
    score = expected_information_gain(bn, {}, "z0")
    assert score >= -1e-9


def test_forward_score_runs_without_hidden_label_access() -> None:
    bn = make_r4_parity(seed=0)
    rng = np.random.default_rng(0)
    score = forward_shapley_residual_score(
        bn,
        {},
        "f0_0",
        remaining_budget=4,
        rng=rng,
        n_rollouts=4,
        exhaustive_sets_max=8,
    )
    assert np.isfinite(score)
    assert score >= -1e-9


def test_agents_run_fixed_budget_episode() -> None:
    bn = make_r4_parity(seed=1)
    rng = np.random.default_rng(1)
    forward_result = run_episode(bn, ForwardSACIAgent(n_rollouts=2, exhaustive_sets_max=4), 4, rng)
    greedy_result = run_episode(bn, GreedyVOIAgent(), 4, rng)
    assert len(forward_result.trajectory) == 4
    assert len(greedy_result.trajectory) == 4
    assert isinstance(forward_result.correct, bool)
