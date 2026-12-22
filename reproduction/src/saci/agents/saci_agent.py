"""Tabular policy for the hindsight training experiments. Unobserved entries are None."""

from __future__ import annotations
from collections import defaultdict
from typing import Optional

import numpy as np

from .base import BaseAgent
from saci.inference.info_gain import entropy


class SACITabularAgent(BaseAgent):
    """Tabular SACI for small synthetic BNs."""

    name = "saci"

    def __init__(
        self,
        bn,
        budget: int,
        seed: int = 0,
        lr: float = 0.5,
        entropy_coef: float = 0.01,
        commit_bonus: float = 1.0,
        info_gain_scale: float = 1.0,
        min_commit_queries: int = 1,
    ):
        super().__init__(bn, budget, seed)
        self.observable_list = sorted(bn.observable)
        self.n_obs = len(self.observable_list)
        # Number of target classes (K). Inferred from posterior length.
        self.K = len(bn.posterior({}))
        # Action layout: [n_obs queries] + [K commit actions]
        self.n_actions = self.n_obs + self.K
        # Tabular logits: dict from state_key -> np.array of length n_actions
        self.theta: dict = defaultdict(lambda: np.zeros(self.n_actions, dtype=float))
        self.lr = lr
        self.entropy_coef = entropy_coef
        self.commit_bonus = commit_bonus
        self.info_gain_scale = info_gain_scale
        self.min_commit_queries = min_commit_queries
        self._train_mode = False

    # -------- helpers ----------
    def _state_key(self, observations: dict[str, int]) -> tuple:
        return tuple(observations.get(v, None) for v in self.observable_list)

    def _valid_action_mask(self, observations: dict[str, int]) -> np.ndarray:
        mask = np.zeros(self.n_actions, dtype=float)
        for i, v in enumerate(self.observable_list):
            if v not in observations:
                mask[i] = 1.0
        # Structural prior: only allow commit actions after enough queries.
        # The default of 1 preserves the original behavior and prevents the
        # degenerate "commit immediately" mode.
        if len(observations) >= self.min_commit_queries:
            for k in range(self.K):
                mask[self.n_obs + k] = 1.0
        return mask

    def _policy_probs(self, state_key, mask: np.ndarray) -> np.ndarray:
        logits = self.theta[state_key].copy()
        logits[mask == 0] = -1e9
        # numerical stable softmax
        m = logits.max()
        e = np.exp(logits - m)
        e *= mask  # zero out invalid
        s = e.sum()
        if s <= 0:
            # fall back to uniform over valid
            return mask / max(mask.sum(), 1.0)
        return e / s

    def _action_to_label(self, idx: int) -> str:
        if idx < self.n_obs:
            return self.observable_list[idx]
        return f"commit_{idx - self.n_obs}"

    # -------- BaseAgent interface --------
    def select_query(
        self, observations: dict[str, int], remaining_budget: int
    ) -> Optional[str]:
        mask = self._valid_action_mask(observations)
        probs = self._policy_probs(self._state_key(observations), mask)
        if self._train_mode:
            idx = int(self.rng.choice(self.n_actions, p=probs))
        else:
            idx = int(np.argmax(probs))
        if idx < self.n_obs:
            return self.observable_list[idx]
        # Commit action — return None to signal commit
        return None

    def commit(self, observations: dict[str, int]) -> int:
        mask = self._valid_action_mask(observations)
        probs = self._policy_probs(self._state_key(observations), mask)
        if self._train_mode:
            idx = int(self.rng.choice(self.n_actions, p=probs))
        else:
            idx = int(np.argmax(probs))
        if idx >= self.n_obs:
            return idx - self.n_obs  # commit class index
        # Should not happen if we got here only after a commit; fallback
        post = self.bn.posterior(observations)
        return int(np.argmax(post))

    def run_episode(self, true_state: dict[str, int]) -> dict:
        """Run one SACI episode, returning standard metrics (matching base)."""
        observations: dict[str, int] = {}
        queries: list[str] = []
        committed = False
        committed_value = -1
        for step in range(self.budget):
            mask = self._valid_action_mask(observations)
            probs = self._policy_probs(self._state_key(observations), mask)
            if self._train_mode:
                idx = int(self.rng.choice(self.n_actions, p=probs))
            else:
                idx = int(np.argmax(probs))
            if idx < self.n_obs:
                node = self.observable_list[idx]
                if node in observations:
                    break  # invalid — should not happen with mask
                queries.append(node)
                observations[node] = true_state[node]
            else:
                committed = True
                committed_value = idx - self.n_obs
                break
        if not committed:
            # forced commit at end of budget — use posterior argmax
            post = self.bn.posterior(observations)
            committed_value = int(np.argmax(post))
        gold = true_state[self.bn.target]
        return dict(
            agent=self.name,
            queries=queries,
            observations=observations,
            predicted=committed_value,
            gold=gold,
            correct=int(committed_value == gold),
            n_queries=len(queries),
            posterior=self.bn.posterior(observations).tolist(),
        )

    # -------- training-only: collect a trajectory with logprobs --------
    def collect_trajectory(self, true_state: dict[str, int]) -> dict:
        """Collect one trajectory with the data needed for REINFORCE update."""
        observations: dict[str, int] = {}
        steps = []  # each entry: (state_key, action_idx, mask)
        rewards = []
        H_prev = entropy(self.bn.posterior(observations))

        committed = False
        committed_value = -1
        for step in range(self.budget):
            sk = self._state_key(observations)
            mask = self._valid_action_mask(observations)
            probs = self._policy_probs(sk, mask)
            idx = int(self.rng.choice(self.n_actions, p=probs))
            steps.append((sk, idx, mask))
            if idx < self.n_obs:
                node = self.observable_list[idx]
                observations[node] = true_state[node]
                H_now = entropy(self.bn.posterior(observations))
                reward = self.info_gain_scale * (H_prev - H_now)
                rewards.append(reward)
                H_prev = H_now
            else:
                committed = True
                committed_value = idx - self.n_obs
                gold = true_state[self.bn.target]
                final_r = self.commit_bonus * (1.0 if committed_value == gold else -1.0)
                rewards.append(final_r)
                break

        if not committed:
            # forced commit; use argmax posterior
            sk = self._state_key(observations)
            mask = self._valid_action_mask(observations)
            probs = self._policy_probs(sk, mask)
            # We did not pick a commit ourselves — give a small negative
            # signal to discourage running out of budget without committing
            post = self.bn.posterior(observations)
            committed_value = int(np.argmax(post))
            gold = true_state[self.bn.target]
            # Append final reward without policy step (no gradient through forced commit)
            forced_reward = (
                self.commit_bonus * (1.0 if committed_value == gold else -1.0) - 0.1
            )  # slight penalty for not deciding to commit
            rewards.append(forced_reward)

        return dict(
            steps=steps,
            rewards=rewards,
            committed=committed,
            committed_value=committed_value,
            gold=true_state[self.bn.target],
            correct=int(committed_value == true_state[self.bn.target]),
            n_queries=sum(1 for _, idx, _ in steps if idx < self.n_obs),
        )
