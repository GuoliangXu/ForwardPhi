"""Belief-GRPO with SCM-Shapley evidence credit.

This trainer keeps the same active-inference POMDP and policy-gradient
update as vanilla Belief-GRPO, but adds a cheap structural credit signal
for the observations actually collected in a trajectory.

For a trajectory evidence set E = {(c_1, v_1), ..., (c_m, v_m)}, define

    F(T) = H(d) - H(d | T)

using posterior inference on the SCM. Each queried evidence item receives
its exact Shapley contribution to F(E). This captures joint-only
information: a parity bit can receive positive credit when it is part of a
jointly identifying set, even if its one-step information gain is zero.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Callable

import numpy as np

from saci.agents.saci_agent import SACITabularAgent
from saci.inference.info_gain import entropy
from .belief_grpo import _logsoftmax_grad


EvidenceItem = tuple[str, int]


def evidence_utility(bn, evidence: tuple[EvidenceItem, ...]) -> float:
    """Total entropy reduction from a realised evidence subset."""
    observations = dict(evidence)
    return entropy(bn.posterior({})) - entropy(bn.posterior(observations))


def kl_evidence_utility(bn, evidence: tuple[EvidenceItem, ...]) -> float:
    """Pointwise information gain KL(P(d|evidence) || P(d)).

    Unlike realised entropy reduction, this utility is non-negative for each
    realised evidence set while its expectation over evidence values equals
    mutual information. This makes it a safer utility for non-uniform public
    BNs.
    """
    observations = dict(evidence)
    prior = np.asarray(bn.posterior({}), dtype=float)
    post = np.asarray(bn.posterior(observations), dtype=float)
    mask = post > 0
    denom = np.maximum(prior[mask], 1e-12)
    return float(np.sum(post[mask] * (np.log(post[mask] / denom) / np.log(2.0))))


def conditional_kl_evidence_utility(
    bn,
    base_observations: dict[str, int],
    evidence: tuple[EvidenceItem, ...],
) -> float:
    """Pointwise KL gain relative to the current belief state."""
    prior = np.asarray(bn.posterior(base_observations), dtype=float)
    observations = {**base_observations, **dict(evidence)}
    post = np.asarray(bn.posterior(observations), dtype=float)
    mask = post > 0
    denom = np.maximum(prior[mask], 1e-12)
    return float(np.sum(post[mask] * (np.log(post[mask] / denom) / np.log(2.0))))


def shapley_evidence_credits(
    bn,
    evidence: list[EvidenceItem],
    *,
    scale: float = 1.0,
) -> np.ndarray:
    """Exact Shapley value for each realised evidence item.

    Cost is O(m * 2^(m-1)) posterior calls for m queried items, independent
    of the total action-space size. For SACI budgets m <= 5 this is cheap.
    """
    m = len(evidence)
    if m == 0:
        return np.zeros(0, dtype=float)

    fact = math.factorial
    denom = fact(m)
    values: dict[frozenset[int], float] = {}

    def F(indices: frozenset[int]) -> float:
        cached = values.get(indices)
        if cached is not None:
            return cached
        subset = tuple(evidence[i] for i in sorted(indices))
        val = evidence_utility(bn, subset)
        values[indices] = val
        return val

    phi = np.zeros(m, dtype=float)
    all_idx = set(range(m))
    for i in range(m):
        others = sorted(all_idx - {i})
        for r in range(m):
            weight = fact(r) * fact(m - r - 1) / denom
            for combo in combinations(others, r):
                S = frozenset(combo)
                phi[i] += weight * (F(S | {i}) - F(S))
    return scale * phi


def shapley_evidence_credits_for_utility(
    bn,
    evidence: list[EvidenceItem],
    *,
    utility_fn: Callable,
    scale: float = 1.0,
) -> np.ndarray:
    """Exact Shapley value for a supplied realised evidence utility."""
    m = len(evidence)
    if m == 0:
        return np.zeros(0, dtype=float)

    fact = math.factorial
    denom = fact(m)
    values: dict[frozenset[int], float] = {}

    def F(indices: frozenset[int]) -> float:
        cached = values.get(indices)
        if cached is not None:
            return cached
        subset = tuple(evidence[i] for i in sorted(indices))
        val = float(utility_fn(bn, subset))
        values[indices] = val
        return val

    phi = np.zeros(m, dtype=float)
    all_idx = set(range(m))
    for i in range(m):
        others = sorted(all_idx - {i})
        for r in range(m):
            weight = fact(r) * fact(m - r - 1) / denom
            for combo in combinations(others, r):
                S = frozenset(combo)
                phi[i] += weight * (F(S | {i}) - F(S))
    return scale * phi


def sampled_shapley_evidence_credits(
    bn,
    evidence: list[EvidenceItem],
    *,
    n_permutations: int = 32,
    seed: int | None = None,
    scale: float = 1.0,
) -> np.ndarray:
    """Monte Carlo Shapley estimator over random evidence orderings.

    Each sampled permutation walks from the empty evidence set to the full
    realised evidence set and assigns every item its incremental contribution
    in that ordering.  The estimator is unbiased for the exact Shapley value.
    It also preserves Shapley efficiency for every sampled permutation:

        sum_i phi_hat_i = F(E)

    up to floating-point error, because the marginal increments telescope.
    Runtime is O(n_permutations * |E|) posterior calls instead of
    O(|E| * 2^(|E|-1)).
    """
    m = len(evidence)
    if m == 0:
        return np.zeros(0, dtype=float)
    if n_permutations <= 0:
        raise ValueError("n_permutations must be positive")

    rng = np.random.default_rng(seed)
    phi = np.zeros(m, dtype=float)
    cache: dict[frozenset[int], float] = {}

    def F(indices: frozenset[int]) -> float:
        cached = cache.get(indices)
        if cached is not None:
            return cached
        subset = tuple(evidence[i] for i in sorted(indices))
        val = evidence_utility(bn, subset)
        cache[indices] = val
        return val

    for _ in range(n_permutations):
        perm = rng.permutation(m)
        seen: frozenset[int] = frozenset()
        prev = F(seen)
        for idx in perm:
            nxt_seen = seen | {int(idx)}
            nxt = F(nxt_seen)
            phi[int(idx)] += nxt - prev
            seen = nxt_seen
            prev = nxt

    return scale * (phi / float(n_permutations))


def singleton_evidence_credits(
    bn,
    evidence: list[EvidenceItem],
    *,
    scale: float = 1.0,
) -> np.ndarray:
    """Realised singleton information carried by each evidence item."""
    if not evidence:
        return np.zeros(0, dtype=float)
    return scale * np.array(
        [evidence_utility(bn, (item,)) for item in evidence],
        dtype=float,
    )


def interaction_shapley_evidence_credits(
    bn,
    evidence: list[EvidenceItem],
    *,
    scale: float = 1.0,
    positive_only: bool = True,
) -> np.ndarray:
    """Shapley interaction residual for each realised evidence item.

    Raw Shapley credit includes both singleton information and interaction
    information. SACI-Phi's structural target is narrower: reward evidence
    when it contributes beyond what its singleton information gain already
    explains. The residual

        psi_i(E) = Phi_i(F, E) - F({i})

    is zero for additive singleton-aligned utilities, and positive for
    joint-only evidence such as parity bits. Clipping negative residuals keeps
    redundant evidence from receiving an auxiliary penalty; the trajectory
    return still handles bad evidence through the normal GRPO term.
    """
    phi = shapley_evidence_credits(bn, evidence, scale=1.0)
    main = singleton_evidence_credits(bn, evidence, scale=1.0)
    residual = phi - main
    if positive_only:
        residual = np.maximum(residual, 0.0)
    return scale * residual


def sampled_interaction_shapley_evidence_credits(
    bn,
    evidence: list[EvidenceItem],
    *,
    n_permutations: int = 32,
    seed: int | None = None,
    scale: float = 1.0,
    positive_only: bool = True,
) -> np.ndarray:
    """Monte Carlo interaction-Shapley residual."""
    phi = sampled_shapley_evidence_credits(
        bn,
        evidence,
        n_permutations=n_permutations,
        seed=seed,
        scale=1.0,
    )
    main = singleton_evidence_credits(bn, evidence, scale=1.0)
    residual = phi - main
    if positive_only:
        residual = np.maximum(residual, 0.0)
    return scale * residual


def kl_positive_residual_evidence_credits(
    bn,
    evidence: list[EvidenceItem],
    *,
    scale: float = 1.0,
    gated: bool = True,
    eps: float = 1e-8,
) -> np.ndarray:
    """KL-Shapley positive residual, optionally gated by realised synergy.

    This is a conservative upgrade over entropy residual credit:

      1. Pointwise KL utility is non-negative for each realised evidence set.
      2. Positive residual preserves the stable joint-evidence signal.
      3. The realised synergy gate suppresses auxiliary credit when the final
         evidence utility is explained by singleton terms.
    """
    if not evidence:
        return np.zeros(0, dtype=float)

    phi = shapley_evidence_credits_for_utility(
        bn,
        evidence,
        utility_fn=kl_evidence_utility,
        scale=1.0,
    )
    singleton = np.array(
        [kl_evidence_utility(bn, (item,)) for item in evidence],
        dtype=float,
    )
    residual = np.maximum(phi - singleton, 0.0)
    if gated:
        total = kl_evidence_utility(bn, tuple(evidence))
        gate = max(total - float(singleton.sum()), 0.0) / max(total, eps)
        residual = gate * residual
    return scale * residual


def belief_conditional_kl_gated_residual_evidence_credits(
    bn,
    evidence: list[EvidenceItem],
    *,
    scale: float = 1.0,
    eps: float = 1e-8,
) -> np.ndarray:
    """Belief-conditional KL-Shapley positive residual credit.

    For each query step j, condition on the realised prefix evidence before j
    and compute Shapley residual credit on the remaining suffix. This makes the
    credit state-dependent: the same evidence item can receive different
    credit depending on the current posterior belief.
    """
    m = len(evidence)
    credits = np.zeros(m, dtype=float)
    for j in range(m):
        base = dict(evidence[:j])
        suffix = list(evidence[j:])
        if not suffix:
            continue

        def utility_fn(_bn, subset, _base=base):
            return conditional_kl_evidence_utility(_bn, _base, tuple(subset))

        phi = shapley_evidence_credits_for_utility(
            bn,
            suffix,
            utility_fn=utility_fn,
            scale=1.0,
        )
        singleton = np.array(
            [conditional_kl_evidence_utility(bn, base, (item,)) for item in suffix],
            dtype=float,
        )
        total = conditional_kl_evidence_utility(bn, base, tuple(suffix))
        gate = max(total - float(singleton.sum()), 0.0) / max(total, eps)
        credits[j] = gate * max(float(phi[0]) - float(singleton[0]), 0.0)
    return scale * credits


def harsanyi_interaction_evidence_credits(
    bn,
    evidence: list[EvidenceItem],
    *,
    scale: float = 1.0,
    utility_fn: Callable = kl_evidence_utility,
) -> np.ndarray:
    """Higher-order Harsanyi interaction credit over realised evidence.

    The player set is the realised evidence set. For each coalition S, the
    Harsanyi dividend is

        Delta(S) = sum_{T subset S} (-1)^{|S|-|T|} F(T).

    SACI's interaction credit distributes only |S| >= 2 dividends equally among
    their member evidence items. It is zero for singleton-additive utilities and
    positive on joint-only evidence such as parity/pair evidence.
    """
    m = len(evidence)
    credits = np.zeros(m, dtype=float)
    if m <= 1:
        return credits

    values: dict[frozenset[int], float] = {}

    def F(indices: frozenset[int]) -> float:
        cached = values.get(indices)
        if cached is not None:
            return cached
        subset = tuple(evidence[i] for i in sorted(indices))
        val = float(utility_fn(bn, subset))
        values[indices] = val
        return val

    all_idx = range(m)
    for size in range(2, m + 1):
        for combo in combinations(all_idx, size):
            dividend = 0.0
            combo_list = list(combo)
            for sub_size in range(0, size + 1):
                for sub_combo in combinations(combo_list, sub_size):
                    T = frozenset(sub_combo)
                    dividend += ((-1.0) ** (size - sub_size)) * F(T)
            share = dividend / float(size)
            for idx in combo:
                credits[idx] += share
    return scale * credits


class ShapleyCreditGRPOTrainer:
    """Belief-GRPO with SCM-Shapley credit on realised query evidence."""

    def __init__(
        self,
        agent: SACITabularAgent,
        bn_factory: Callable,
        group_size: int = 8,
        gamma: float = 1.0,
        lr: float = 0.3,
        entropy_coef: float = 0.005,
        shapley_lambda: float = 1.0,
        standardize_credit: bool = True,
        shapley_permutations: int | None = None,
        credit_mode: str = "raw",
        seed: int = 0,
        verbose_every: int = 200,
    ):
        self.agent = agent
        self.bn_factory = bn_factory
        self.G = group_size
        self.gamma = gamma
        self.lr = lr
        self.entropy_coef = entropy_coef
        self.shapley_lambda = shapley_lambda
        self.standardize_credit = standardize_credit
        self.shapley_permutations = shapley_permutations
        if credit_mode not in {"raw", "interaction"}:
            raise ValueError("credit_mode must be 'raw' or 'interaction'")
        self.credit_mode = credit_mode
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.verbose_every = verbose_every
        self._history = []

    def _compute_credits(self, bn, evidence_order: list[EvidenceItem]) -> np.ndarray:
        """Compute per-evidence structural credits for one trajectory."""
        if self.credit_mode == "raw":
            if self.shapley_permutations is None:
                return shapley_evidence_credits(
                    bn,
                    evidence_order,
                    scale=self.agent.info_gain_scale,
                )
            return sampled_shapley_evidence_credits(
                bn,
                evidence_order,
                n_permutations=self.shapley_permutations,
                seed=int(self.rng.integers(0, 2**32 - 1)),
                scale=self.agent.info_gain_scale,
            )

        if self.shapley_permutations is None:
            return interaction_shapley_evidence_credits(
                bn,
                evidence_order,
                scale=self.agent.info_gain_scale,
            )
        return sampled_interaction_shapley_evidence_credits(
            bn,
            evidence_order,
            n_permutations=self.shapley_permutations,
            seed=int(self.rng.integers(0, 2**32 - 1)),
            scale=self.agent.info_gain_scale,
        )

    def _collect_trajectory_with_obs(self, true_state: dict[str, int]) -> dict:
        """Collect a trajectory and retain observations before each action."""
        bn = self.agent.bn
        observations: dict[str, int] = {}
        steps = []
        observations_at = []
        evidence_order: list[EvidenceItem] = []
        query_step_to_evidence_idx: dict[int, int] = {}
        rewards = []
        H_prev = entropy(bn.posterior(observations))

        committed = False
        committed_value = -1
        for step in range(self.agent.budget):
            sk = self.agent._state_key(observations)
            mask = self.agent._valid_action_mask(observations)
            probs = self.agent._policy_probs(sk, mask)
            idx = int(self.agent.rng.choice(self.agent.n_actions, p=probs))
            steps.append((sk, idx, mask))
            observations_at.append(dict(observations))

            if idx < self.agent.n_obs:
                node = self.agent.observable_list[idx]
                value = true_state[node]
                observations[node] = value
                query_step_to_evidence_idx[len(steps) - 1] = len(evidence_order)
                evidence_order.append((node, value))
                H_now = entropy(bn.posterior(observations))
                rewards.append(self.agent.info_gain_scale * (H_prev - H_now))
                H_prev = H_now
            else:
                committed = True
                committed_value = idx - self.agent.n_obs
                gold = true_state[bn.target]
                rewards.append(
                    self.agent.commit_bonus * (1.0 if committed_value == gold else -1.0)
                )
                break

        if not committed:
            post = bn.posterior(observations)
            committed_value = int(np.argmax(post))
            gold = true_state[bn.target]
            rewards.append(
                self.agent.commit_bonus * (1.0 if committed_value == gold else -1.0)
                - 0.1
            )

        credits = self._compute_credits(bn, evidence_order)

        return dict(
            steps=steps,
            observations_at=observations_at,
            evidence_order=evidence_order,
            query_step_to_evidence_idx=query_step_to_evidence_idx,
            shapley_credits=credits,
            rewards=rewards,
            committed=committed,
            committed_value=committed_value,
            gold=true_state[bn.target],
            correct=int(committed_value == true_state[bn.target]),
            n_queries=sum(1 for _, idx, _ in steps if idx < self.agent.n_obs),
        )

    def train(self, n_episodes: int) -> list[dict]:
        self.agent._train_mode = True
        ep_log = []

        for ep in range(n_episodes):
            bn = self.bn_factory()
            seed_for_bn = int(self.rng.integers(0, 1_000_000))
            bn.seed(seed_for_bn)
            self.agent.bn = bn

            trajs = []
            for g in range(self.G):
                bn.seed(seed_for_bn * 1000 + g)
                self.agent.rng = np.random.default_rng(seed_for_bn * 1000 + g)
                true = bn.sample()
                trajs.append(self._collect_trajectory_with_obs(true))

            returns = []
            for tj in trajs:
                G_t = 0.0
                for r in reversed(tj["rewards"]):
                    G_t = r + self.gamma * G_t
                returns.append(G_t)
            returns = np.array(returns, dtype=float)
            group_advs = (returns - returns.mean()) / (returns.std() + 1e-6)

            raw_credit_by_step: dict[tuple[int, int], float] = {}
            all_query_credits = []
            for tj_idx, tj in enumerate(trajs):
                for step_idx, evidence_idx in tj["query_step_to_evidence_idx"].items():
                    credit = float(tj["shapley_credits"][evidence_idx])
                    raw_credit_by_step[(tj_idx, step_idx)] = credit
                    all_query_credits.append(credit)

            if self.standardize_credit and all_query_credits:
                credit_arr = np.array(all_query_credits, dtype=float)
                credit_mu = float(credit_arr.mean())
                credit_sigma = float(credit_arr.std() + 1e-6)
            else:
                credit_mu = 0.0
                credit_sigma = 1.0

            for tj_idx, (tj, A_group) in enumerate(zip(trajs, group_advs)):
                for step_idx, (sk, action, mask) in enumerate(tj["steps"]):
                    credit_adv = 0.0
                    if action < self.agent.n_obs:
                        raw_credit = raw_credit_by_step.get((tj_idx, step_idx), 0.0)
                        credit_adv = (raw_credit - credit_mu) / credit_sigma

                    advantage = A_group + self.shapley_lambda * credit_adv

                    grad = _logsoftmax_grad(self.agent.theta[sk], mask, action)
                    self.agent.theta[sk] += self.lr * advantage * grad

                    if self.entropy_coef > 0:
                        logits = self.agent.theta[sk].copy()
                        logits[mask == 0] = -1e9
                        m = logits.max()
                        e = np.exp(logits - m) * mask
                        pi = e / max(e.sum(), 1e-12)
                        valid = mask > 0
                        ent = -(pi[valid] * np.log(pi[valid] + 1e-12)).sum()
                        ent_grad = np.zeros_like(self.agent.theta[sk])
                        ent_grad[valid] = pi[valid] * (-np.log(pi[valid] + 1e-12) - ent)
                        self.agent.theta[sk] += self.lr * self.entropy_coef * ent_grad

            ep_log.append(
                dict(
                    episode=ep,
                    accuracy=sum(t["correct"] for t in trajs) / len(trajs),
                    avg_return=float(returns.mean()),
                    avg_queries=float(np.mean([t["n_queries"] for t in trajs])),
                    avg_shapley=float(np.mean(all_query_credits))
                    if all_query_credits
                    else 0.0,
                    n_states=len(self.agent.theta),
                )
            )
            if (ep + 1) % self.verbose_every == 0:
                recent = ep_log[-self.verbose_every :]
                print(
                    f"  [ep {ep + 1:5d}] "
                    f"acc={np.mean([r['accuracy'] for r in recent]):.3f}  "
                    f"avg_ret={np.mean([r['avg_return'] for r in recent]):+.3f}  "
                    f"avg_q={np.mean([r['avg_queries'] for r in recent]):.2f}  "
                    f"n_states={ep_log[-1]['n_states']}"
                )

        self.agent._train_mode = False
        self._history = ep_log
        return ep_log


class ShapleyRewardGRPOTrainer(ShapleyCreditGRPOTrainer):
    """Parameter-free Shapley reward redistribution.

    Unlike `ShapleyCreditGRPOTrainer`, this variant does not add a tunable
    auxiliary term. It replaces query-step information-gain rewards with
    the Shapley redistribution of the final evidence utility:

        sum_t r_query,t^Phi = H(d) - H(d | E)

    Commit rewards are kept as-is. Policy updates use normalized
    reward-to-go over the redistributed rewards. This tests whether the
    structural evidence credit can stand on its own without a λ sweep.
    """

    def train(self, n_episodes: int) -> list[dict]:
        self.agent._train_mode = True
        ep_log = []

        for ep in range(n_episodes):
            bn = self.bn_factory()
            seed_for_bn = int(self.rng.integers(0, 1_000_000))
            bn.seed(seed_for_bn)
            self.agent.bn = bn

            trajs = []
            for g in range(self.G):
                bn.seed(seed_for_bn * 1000 + g)
                self.agent.rng = np.random.default_rng(seed_for_bn * 1000 + g)
                true = bn.sample()
                trajs.append(self._collect_trajectory_with_obs(true))

            step_records = []
            traj_returns = []
            for tj_idx, tj in enumerate(trajs):
                redistributed = [0.0] * len(tj["rewards"])
                for step_idx, (sk, action, mask) in enumerate(tj["steps"]):
                    if action < self.agent.n_obs:
                        evidence_idx = tj["query_step_to_evidence_idx"][step_idx]
                        redistributed[step_idx] = float(
                            tj["shapley_credits"][evidence_idx]
                        )
                    else:
                        redistributed[step_idx] = float(tj["rewards"][step_idx])
                # Forced commit reward has no policy step but should affect
                # reward-to-go for preceding query actions.
                if len(tj["rewards"]) > len(tj["steps"]):
                    redistributed[-1] = float(tj["rewards"][-1])

                G = [0.0] * (len(redistributed) + 1)
                for t in range(len(redistributed) - 1, -1, -1):
                    G[t] = redistributed[t] + self.gamma * G[t + 1]
                traj_returns.append(G[0])

                for step_idx, (sk, action, mask) in enumerate(tj["steps"]):
                    step_records.append((sk, action, mask, G[step_idx]))

            raw_advs = np.array([x[3] for x in step_records], dtype=float)
            if len(raw_advs) > 0:
                advs = (raw_advs - raw_advs.mean()) / (raw_advs.std() + 1e-6)
            else:
                advs = raw_advs

            for (sk, action, mask, _), advantage in zip(step_records, advs):
                grad = _logsoftmax_grad(self.agent.theta[sk], mask, action)
                self.agent.theta[sk] += self.lr * advantage * grad

                if self.entropy_coef > 0:
                    logits = self.agent.theta[sk].copy()
                    logits[mask == 0] = -1e9
                    m = logits.max()
                    e = np.exp(logits - m) * mask
                    pi = e / max(e.sum(), 1e-12)
                    valid = mask > 0
                    ent = -(pi[valid] * np.log(pi[valid] + 1e-12)).sum()
                    ent_grad = np.zeros_like(self.agent.theta[sk])
                    ent_grad[valid] = pi[valid] * (-np.log(pi[valid] + 1e-12) - ent)
                    self.agent.theta[sk] += self.lr * self.entropy_coef * ent_grad

            ep_log.append(
                dict(
                    episode=ep,
                    accuracy=sum(t["correct"] for t in trajs) / len(trajs),
                    avg_return=float(np.mean(traj_returns)),
                    avg_queries=float(np.mean([t["n_queries"] for t in trajs])),
                    avg_shapley=float(
                        np.mean(
                            [
                                np.mean(t["shapley_credits"])
                                for t in trajs
                                if len(t["shapley_credits"]) > 0
                            ]
                        )
                    )
                    if any(len(t["shapley_credits"]) > 0 for t in trajs)
                    else 0.0,
                    n_states=len(self.agent.theta),
                )
            )
            if (ep + 1) % self.verbose_every == 0:
                recent = ep_log[-self.verbose_every :]
                print(
                    f"  [ep {ep + 1:5d}] "
                    f"acc={np.mean([r['accuracy'] for r in recent]):.3f}  "
                    f"avg_ret={np.mean([r['avg_return'] for r in recent]):+.3f}  "
                    f"avg_q={np.mean([r['avg_queries'] for r in recent]):.2f}  "
                    f"n_states={ep_log[-1]['n_states']}"
                )

        self.agent._train_mode = False
        self._history = ep_log
        return ep_log


class UnitShapleyCreditGRPOTrainer(ShapleyCreditGRPOTrainer):
    """Fixed, no-sweep Shapley auxiliary credit.

    This is the cleaner method variant for reporting: raw Shapley evidence
    credit is added at unit weight and is not centered or standardized.
    The only scale comes from the task reward definition itself.
    """

    def __init__(
        self,
        agent: SACITabularAgent,
        bn_factory: Callable,
        group_size: int = 8,
        gamma: float = 1.0,
        lr: float = 0.3,
        entropy_coef: float = 0.005,
        shapley_permutations: int | None = None,
        seed: int = 0,
        verbose_every: int = 200,
    ):
        super().__init__(
            agent=agent,
            bn_factory=bn_factory,
            group_size=group_size,
            gamma=gamma,
            lr=lr,
            entropy_coef=entropy_coef,
            shapley_lambda=1.0,
            standardize_credit=False,
            shapley_permutations=shapley_permutations,
            credit_mode="raw",
            seed=seed,
            verbose_every=verbose_every,
        )


class UnitInteractionShapleyCreditGRPOTrainer(ShapleyCreditGRPOTrainer):
    """Fixed, no-sweep interaction-Shapley auxiliary credit.

    This variant credits only the positive Shapley residual beyond singleton
    evidence utility. It is intended for the narrowed SACI-Phi claim: improve
    active inference when useful evidence is synergistic, while reducing
    unnecessary auxiliary shaping on greedy-aligned tasks.
    """

    def __init__(
        self,
        agent: SACITabularAgent,
        bn_factory: Callable,
        group_size: int = 8,
        gamma: float = 1.0,
        lr: float = 0.3,
        entropy_coef: float = 0.005,
        shapley_permutations: int | None = None,
        seed: int = 0,
        verbose_every: int = 200,
    ):
        super().__init__(
            agent=agent,
            bn_factory=bn_factory,
            group_size=group_size,
            gamma=gamma,
            lr=lr,
            entropy_coef=entropy_coef,
            shapley_lambda=1.0,
            standardize_credit=False,
            shapley_permutations=shapley_permutations,
            credit_mode="interaction",
            seed=seed,
            verbose_every=verbose_every,
        )


class KLHarsanyiInteractionReturnGRPOTrainer(ShapleyCreditGRPOTrainer):
    """Objective-consistent KL-Harsanyi interaction return trainer.

    This variant uses pointwise KL utility and Harsanyi higher-order
    interaction credit, then trains on shaped reward-to-go:

        G_t = sum_{k>=t} r_k + sum_{k>=t, query} psi_k.

    It is intended as an experimental method upgrade over the immediate
    `A_GRPO + psi_t` shaping rule.
    """

    def __init__(
        self,
        agent: SACITabularAgent,
        bn_factory: Callable,
        group_size: int = 8,
        gamma: float = 1.0,
        lr: float = 0.3,
        entropy_coef: float = 0.005,
        interaction_scale: float = 1.0,
        seed: int = 0,
        verbose_every: int = 200,
    ):
        super().__init__(
            agent=agent,
            bn_factory=bn_factory,
            group_size=group_size,
            gamma=gamma,
            lr=lr,
            entropy_coef=entropy_coef,
            shapley_lambda=interaction_scale,
            standardize_credit=False,
            shapley_permutations=None,
            credit_mode="interaction",
            seed=seed,
            verbose_every=verbose_every,
        )

    def _compute_credits(self, bn, evidence_order: list[EvidenceItem]) -> np.ndarray:
        return harsanyi_interaction_evidence_credits(
            bn,
            evidence_order,
            scale=self.agent.info_gain_scale,
            utility_fn=kl_evidence_utility,
        )

    def train(self, n_episodes: int) -> list[dict]:
        self.agent._train_mode = True
        ep_log = []

        for ep in range(n_episodes):
            bn = self.bn_factory()
            seed_for_bn = int(self.rng.integers(0, 1_000_000))
            bn.seed(seed_for_bn)
            self.agent.bn = bn

            trajs = []
            for g in range(self.G):
                bn.seed(seed_for_bn * 1000 + g)
                self.agent.rng = np.random.default_rng(seed_for_bn * 1000 + g)
                true = bn.sample()
                trajs.append(self._collect_trajectory_with_obs(true))

            step_records = []
            traj_returns = []
            for tj in trajs:
                shaped_rewards = [float(r) for r in tj["rewards"]]
                for step_idx, (sk, action, mask) in enumerate(tj["steps"]):
                    if action < self.agent.n_obs:
                        evidence_idx = tj["query_step_to_evidence_idx"][step_idx]
                        shaped_rewards[step_idx] += self.shapley_lambda * float(
                            tj["shapley_credits"][evidence_idx]
                        )

                G = [0.0] * (len(shaped_rewards) + 1)
                for t in range(len(shaped_rewards) - 1, -1, -1):
                    G[t] = shaped_rewards[t] + self.gamma * G[t + 1]
                traj_returns.append(G[0])

                for step_idx, (sk, action, mask) in enumerate(tj["steps"]):
                    step_records.append((sk, action, mask, G[step_idx]))

            raw_advs = np.array([x[3] for x in step_records], dtype=float)
            if len(raw_advs) > 0:
                advs = (raw_advs - raw_advs.mean()) / (raw_advs.std() + 1e-6)
            else:
                advs = raw_advs

            for (sk, action, mask, _), advantage in zip(step_records, advs):
                grad = _logsoftmax_grad(self.agent.theta[sk], mask, action)
                self.agent.theta[sk] += self.lr * float(advantage) * grad

                if self.entropy_coef > 0:
                    logits = self.agent.theta[sk].copy()
                    logits[mask == 0] = -1e9
                    m = logits.max()
                    e = np.exp(logits - m) * mask
                    pi = e / max(e.sum(), 1e-12)
                    valid = mask > 0
                    ent = -(pi[valid] * np.log(pi[valid] + 1e-12)).sum()
                    ent_grad = np.zeros_like(self.agent.theta[sk])
                    ent_grad[valid] = pi[valid] * (-np.log(pi[valid] + 1e-12) - ent)
                    self.agent.theta[sk] += self.lr * self.entropy_coef * ent_grad

            all_query_credits = [
                float(c) for tj in trajs for c in tj["shapley_credits"]
            ]
            ep_log.append(
                dict(
                    episode=ep,
                    accuracy=sum(t["correct"] for t in trajs) / len(trajs),
                    avg_return=float(np.mean(traj_returns)),
                    avg_queries=float(np.mean([t["n_queries"] for t in trajs])),
                    avg_shapley=float(np.mean(all_query_credits))
                    if all_query_credits
                    else 0.0,
                    n_states=len(self.agent.theta),
                )
            )
            if (ep + 1) % self.verbose_every == 0:
                recent = ep_log[-self.verbose_every :]
                print(
                    f"  [ep {ep + 1:5d}] "
                    f"acc={np.mean([r['accuracy'] for r in recent]):.3f}  "
                    f"avg_ret={np.mean([r['avg_return'] for r in recent]):+.3f}  "
                    f"avg_q={np.mean([r['avg_queries'] for r in recent]):.2f}  "
                    f"n_states={ep_log[-1]['n_states']}"
                )

        self.agent._train_mode = False
        self._history = ep_log
        return ep_log


class UnitKLGatedResidualCreditGRPOTrainer(ShapleyCreditGRPOTrainer):
    """Fixed KL-positive gated residual auxiliary credit.

    This variant keeps the stable immediate-credit update from SACI-Phi, but
    replaces entropy utility with pointwise KL utility and gates the residual by
    realised higher-order evidence synergy. It is intended as a conservative
    method-upgrade candidate for public BNs with non-uniform targets.
    """

    def __init__(
        self,
        agent: SACITabularAgent,
        bn_factory: Callable,
        group_size: int = 8,
        gamma: float = 1.0,
        lr: float = 0.3,
        entropy_coef: float = 0.005,
        seed: int = 0,
        verbose_every: int = 200,
    ):
        super().__init__(
            agent=agent,
            bn_factory=bn_factory,
            group_size=group_size,
            gamma=gamma,
            lr=lr,
            entropy_coef=entropy_coef,
            shapley_lambda=1.0,
            standardize_credit=False,
            shapley_permutations=None,
            credit_mode="interaction",
            seed=seed,
            verbose_every=verbose_every,
        )

    def _compute_credits(self, bn, evidence_order: list[EvidenceItem]) -> np.ndarray:
        return kl_positive_residual_evidence_credits(
            bn,
            evidence_order,
            scale=self.agent.info_gain_scale,
            gated=True,
        )


class UnitBeliefConditionalKLGatedResidualGRPOTrainer(ShapleyCreditGRPOTrainer):
    """Belief-conditional KL-gated residual auxiliary credit.

    This candidate keeps the current SACI-Phi policy update but makes the
    residual credit conditional on the belief state before each query.
    """

    def __init__(
        self,
        agent: SACITabularAgent,
        bn_factory: Callable,
        group_size: int = 8,
        gamma: float = 1.0,
        lr: float = 0.3,
        entropy_coef: float = 0.005,
        seed: int = 0,
        verbose_every: int = 200,
    ):
        super().__init__(
            agent=agent,
            bn_factory=bn_factory,
            group_size=group_size,
            gamma=gamma,
            lr=lr,
            entropy_coef=entropy_coef,
            shapley_lambda=1.0,
            standardize_credit=False,
            shapley_permutations=None,
            credit_mode="interaction",
            seed=seed,
            verbose_every=verbose_every,
        )

    def _compute_credits(self, bn, evidence_order: list[EvidenceItem]) -> np.ndarray:
        return belief_conditional_kl_gated_residual_evidence_credits(
            bn,
            evidence_order,
            scale=self.agent.info_gain_scale,
        )


class ForwardShapleyActorGRPOTrainer:
    """GRPO with forward Shapley-derived state-action actor credit.

    This is the RL version of Forward-SACI-Phi.  For a sampled query action
    a_t in belief state s_t, the trainer estimates

        E[psi_t^forward | s_t, a_t]

    before the action value is observed, and adds it at fixed coefficient to
    the group-relative actor advantage.  Unlike hindsight Shapley trainers,
    this credit is state-action conditional and can train an actor toward
    queries whose value appears through future evidence combinations.
    """

    def __init__(
        self,
        agent: SACITabularAgent,
        bn_factory: Callable,
        group_size: int = 8,
        gamma: float = 1.0,
        lr: float = 0.3,
        entropy_coef: float = 0.005,
        n_rollouts: int = 8,
        exhaustive_sets_max: int = 0,
        future_aggregation: str = "max",
        seed: int = 0,
        verbose_every: int = 200,
    ):
        self.agent = agent
        self.bn_factory = bn_factory
        self.G = int(group_size)
        self.gamma = float(gamma)
        self.lr = float(lr)
        self.entropy_coef = float(entropy_coef)
        self.n_rollouts = int(n_rollouts)
        self.exhaustive_sets_max = int(exhaustive_sets_max)
        self.future_aggregation = future_aggregation
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.verbose_every = int(verbose_every)
        self._history = []

    def _collect_trajectory(self, true_state: dict[str, int]) -> dict:
        bn = self.agent.bn
        observations: dict[str, int] = {}
        steps = []
        rewards = []
        forward_credits: list[float] = []
        H_prev = entropy(bn.posterior(observations))

        committed = False
        committed_value = -1
        for step in range(self.agent.budget):
            sk = self.agent._state_key(observations)
            mask = self.agent._valid_action_mask(observations)
            probs = self.agent._policy_probs(sk, mask)
            idx = int(self.agent.rng.choice(self.agent.n_actions, p=probs))
            steps.append((sk, idx, mask))

            if idx < self.agent.n_obs:
                from saci.agents.forward_shapley import (
                    forward_shapley_residual_score,
                )

                node = self.agent.observable_list[idx]
                remaining_budget = self.agent.budget - step
                credit = forward_shapley_residual_score(
                    bn,
                    observations,
                    node,
                    remaining_budget,
                    self.rng,
                    n_rollouts=self.n_rollouts,
                    exhaustive_sets_max=self.exhaustive_sets_max,
                    future_aggregation=self.future_aggregation,
                )
                forward_credits.append(float(credit) * self.agent.info_gain_scale)

                observations[node] = true_state[node]
                H_now = entropy(bn.posterior(observations))
                rewards.append(self.agent.info_gain_scale * (H_prev - H_now))
                H_prev = H_now
            else:
                forward_credits.append(0.0)
                committed = True
                committed_value = idx - self.agent.n_obs
                gold = true_state[bn.target]
                rewards.append(
                    self.agent.commit_bonus * (1.0 if committed_value == gold else -1.0)
                )
                break

        if not committed:
            post = bn.posterior(observations)
            committed_value = int(np.argmax(post))
            gold = true_state[bn.target]
            rewards.append(
                self.agent.commit_bonus * (1.0 if committed_value == gold else -1.0)
                - 0.1
            )

        return dict(
            steps=steps,
            rewards=rewards,
            forward_credits=forward_credits,
            committed=committed,
            committed_value=committed_value,
            gold=true_state[bn.target],
            correct=int(committed_value == true_state[bn.target]),
            n_queries=sum(1 for _, idx, _ in steps if idx < self.agent.n_obs),
        )

    def train(self, n_episodes: int) -> list[dict]:
        self.agent._train_mode = True
        ep_log = []

        for ep in range(n_episodes):
            bn = self.bn_factory()
            seed_for_bn = int(self.rng.integers(0, 1_000_000))
            bn.seed(seed_for_bn)
            self.agent.bn = bn

            trajs = []
            for g in range(self.G):
                bn.seed(seed_for_bn * 1000 + g)
                self.agent.rng = np.random.default_rng(seed_for_bn * 1000 + g)
                true = bn.sample()
                trajs.append(self._collect_trajectory(true))

            returns = []
            for tj in trajs:
                G_t = 0.0
                for r in reversed(tj["rewards"]):
                    G_t = r + self.gamma * G_t
                returns.append(G_t)
            returns = np.array(returns, dtype=float)
            group_advs = (returns - returns.mean()) / (returns.std() + 1e-6)

            for tj, group_adv in zip(trajs, group_advs):
                for step_idx, (sk, action, mask) in enumerate(tj["steps"]):
                    forward_adv = (
                        float(tj["forward_credits"][step_idx])
                        if action < self.agent.n_obs
                        else 0.0
                    )
                    advantage = float(group_adv) + forward_adv
                    grad = _logsoftmax_grad(self.agent.theta[sk], mask, action)
                    self.agent.theta[sk] += self.lr * advantage * grad

                    if self.entropy_coef > 0:
                        logits = self.agent.theta[sk].copy()
                        logits[mask == 0] = -1e9
                        m = logits.max()
                        e = np.exp(logits - m) * mask
                        pi = e / max(e.sum(), 1e-12)
                        valid = mask > 0
                        ent = -(pi[valid] * np.log(pi[valid] + 1e-12)).sum()
                        ent_grad = np.zeros_like(self.agent.theta[sk])
                        ent_grad[valid] = pi[valid] * (-np.log(pi[valid] + 1e-12) - ent)
                        self.agent.theta[sk] += self.lr * self.entropy_coef * ent_grad

            all_forward = [
                float(c) for tj in trajs for c in tj["forward_credits"] if c > 0.0
            ]
            ep_log.append(
                dict(
                    episode=ep,
                    accuracy=sum(t["correct"] for t in trajs) / len(trajs),
                    avg_return=float(returns.mean()),
                    avg_queries=float(np.mean([t["n_queries"] for t in trajs])),
                    avg_forward_credit=float(np.mean(all_forward))
                    if all_forward
                    else 0.0,
                    n_states=len(self.agent.theta),
                )
            )
            if (ep + 1) % self.verbose_every == 0:
                recent = ep_log[-self.verbose_every :]
                print(
                    f"  [ep {ep + 1:5d}] "
                    f"acc={np.mean([r['accuracy'] for r in recent]):.3f}  "
                    f"avg_ret={np.mean([r['avg_return'] for r in recent]):+.3f}  "
                    f"avg_q={np.mean([r['avg_queries'] for r in recent]):.2f}  "
                    f"avg_fwd={np.mean([r['avg_forward_credit'] for r in recent]):.4f}  "
                    f"n_states={ep_log[-1]['n_states']}"
                )

        self.agent._train_mode = False
        self._history = ep_log
        return ep_log
