"""
Belief-GRPO trainer (simplified): Group-relative REINFORCE on tabular policy.

Per-step reward: info gain (entropy reduction) + terminal commit bonus.
Advantage: per-trajectory return normalized within a group of G trajectories.

This is the Tier 1 prototype. Tier 2 will replace tabular policy with neural
network on belief encoding.
"""

from __future__ import annotations
from typing import Callable

import numpy as np

from saci.agents.saci_agent import SACITabularAgent


def _logsoftmax_grad(theta: np.ndarray, mask: np.ndarray, action: int):
    """Gradient of log pi(a|s) w.r.t. theta for masked softmax.

    pi(a|s) = exp(theta_a) * mask_a / sum_b exp(theta_b) * mask_b
    log pi = theta_a - logsumexp(theta_b for b in valid)

    d log pi / d theta_b =  1[b == a] - pi(b|s)  (for valid b only)
    """
    logits = theta.copy()
    logits[mask == 0] = -1e9
    m = logits.max()
    e = np.exp(logits - m) * mask
    pi = e / max(e.sum(), 1e-12)
    grad = -pi
    grad[action] += 1.0
    grad *= mask  # invalid actions get zero gradient
    return grad


class BeliefGRPOTrainer:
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
        self.agent = agent
        self.bn_factory = bn_factory
        self.G = group_size
        self.gamma = gamma
        self.lr = lr
        self.entropy_coef = entropy_coef
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.verbose_every = verbose_every
        self._history = []

    def train(self, n_episodes: int) -> list[dict]:
        """Train for n_episodes (each: G trajectories on a fresh BN sample)."""
        self.agent._train_mode = True
        ep_log = []

        for ep in range(n_episodes):
            bn = self.bn_factory()
            seed_for_bn = int(self.rng.integers(0, 1_000_000))
            bn.seed(seed_for_bn)

            self.agent.bn = bn
            # Generate G trajectories
            trajs = []
            for g in range(self.G):
                bn.seed(seed_for_bn * 1000 + g)
                self.agent.rng = np.random.default_rng(seed_for_bn * 1000 + g)
                true = bn.sample()
                traj = self.agent.collect_trajectory(true)
                trajs.append(traj)

            # Compute returns per traj
            returns = []
            for tj in trajs:
                G_t = 0.0
                # discounted sum
                for r in reversed(tj["rewards"]):
                    G_t = r + self.gamma * G_t
                returns.append(G_t)
            returns = np.array(returns, dtype=float)

            # Group-relative advantage
            mu = returns.mean()
            sigma = returns.std() + 1e-6
            advs = (returns - mu) / sigma  # length G

            # REINFORCE-style update
            for tj, A in zip(trajs, advs):
                # reward-to-go advantage propagated through all steps in trajectory
                for sk, action, mask in tj["steps"]:
                    grad = _logsoftmax_grad(
                        self.agent.theta[sk],
                        mask,
                        action,
                    )
                    self.agent.theta[sk] += self.lr * A * grad
                    # entropy bonus encouraging exploration
                    if self.entropy_coef > 0:
                        # gradient of policy entropy wrt theta:
                        logits = self.agent.theta[sk].copy()
                        logits[mask == 0] = -1e9
                        m = logits.max()
                        e = np.exp(logits - m) * mask
                        pi = e / max(e.sum(), 1e-12)
                        # d(-sum pi log pi)/d theta_k = pi_k * (-log pi_k - H(pi))
                        # We do gradient ascent on entropy = move theta_k toward -log pi_k
                        valid = mask > 0
                        ent = -(pi[valid] * np.log(pi[valid] + 1e-12)).sum()
                        ent_grad = np.zeros_like(self.agent.theta[sk])
                        ent_grad[valid] = pi[valid] * (-np.log(pi[valid] + 1e-12) - ent)
                        self.agent.theta[sk] += self.lr * self.entropy_coef * ent_grad

            # Logging
            n_correct = sum(t["correct"] for t in trajs)
            avg_n_q = np.mean([t["n_queries"] for t in trajs])
            avg_ret = mu
            ep_log.append(
                dict(
                    episode=ep,
                    accuracy=n_correct / len(trajs),
                    avg_return=avg_ret,
                    avg_queries=avg_n_q,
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
