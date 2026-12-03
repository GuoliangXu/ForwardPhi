"""Acquisition agents for the standalone SCM mechanism probes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bn import DiscreteBN
from .scoring import expected_information_gain, forward_shapley_residual_score


@dataclass
class EpisodeResult:
    correct: bool
    prediction: int
    target: int
    trajectory: list[str]


class AcquisitionAgent:
    """Base class for fixed-budget active feature acquisition."""

    def select(
        self,
        bn: DiscreteBN,
        observations: dict[str, int],
        remaining_budget: int,
        rng: np.random.Generator,
    ) -> str:
        raise NotImplementedError


@dataclass
class RandomAgent(AcquisitionAgent):
    """Uniform random acquisition over unobserved features."""

    def select(
        self,
        bn: DiscreteBN,
        observations: dict[str, int],
        remaining_budget: int,
        rng: np.random.Generator,
    ) -> str:
        del remaining_budget
        choices = sorted(v for v in bn.observable if v not in observations)
        return str(rng.choice(choices))


@dataclass
class GreedyVOIAgent(AcquisitionAgent):
    """Exact one-step expected information gain under the known BN."""

    def select(
        self,
        bn: DiscreteBN,
        observations: dict[str, int],
        remaining_budget: int,
        rng: np.random.Generator,
    ) -> str:
        del remaining_budget, rng
        choices = sorted(v for v in bn.observable if v not in observations)
        scores = [(expected_information_gain(bn, observations, v), v) for v in choices]
        return max(scores, key=lambda item: (item[0], item[1]))[1]


@dataclass
class ForwardSACIAgent(AcquisitionAgent):
    """Forward-SACI acquisition score for SCM/BN probes.

    The action score is immediate exact VOI plus a belief-conditional,
    budget-truncated Forward Shapley residual term.  This mirrors the paper's
    mechanism-probe setting; the AFABench CUBE-NM overlay contains the
    benchmark-specific Monte Carlo Forward Shapley implementation used for the
    external benchmark result.
    """

    residual_weight: float = 1.0
    n_rollouts: int = 16
    exhaustive_sets_max: int = 64
    aggregation: str = "max"

    def select(
        self,
        bn: DiscreteBN,
        observations: dict[str, int],
        remaining_budget: int,
        rng: np.random.Generator,
    ) -> str:
        choices = sorted(v for v in bn.observable if v not in observations)
        scored: list[tuple[float, str]] = []
        for action in choices:
            immediate = expected_information_gain(bn, observations, action)
            forward = forward_shapley_residual_score(
                bn,
                observations,
                action,
                remaining_budget,
                rng,
                n_rollouts=self.n_rollouts,
                exhaustive_sets_max=self.exhaustive_sets_max,
                aggregation=self.aggregation,
            )
            scored.append((immediate + self.residual_weight * forward, action))
        return max(scored, key=lambda item: (item[0], item[1]))[1]


def run_episode(
    bn: DiscreteBN,
    agent: AcquisitionAgent,
    budget: int,
    rng: np.random.Generator,
) -> EpisodeResult:
    """Run one fixed-budget acquisition episode and posterior-MAP commit."""

    latent_case = bn.sample()
    observations: dict[str, int] = {}
    trajectory: list[str] = []
    for step in range(int(budget)):
        action = agent.select(bn, observations, int(budget) - step, rng)
        observations[action] = int(latent_case[action])
        trajectory.append(action)
    posterior = bn.posterior(observations)
    prediction = int(np.argmax(posterior))
    target = int(latent_case[bn.target])
    return EpisodeResult(
        correct=prediction == target,
        prediction=prediction,
        target=target,
        trajectory=trajectory,
    )
