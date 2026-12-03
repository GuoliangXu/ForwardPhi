"""Small exact-inference discrete Bayesian-network backend.

This file is intentionally self-contained for the artifact.  It supports the
SCM/BN mechanism probes used in the paper without requiring pgmpy or external
BN repositories.  Larger public-BN experiments in the paper were run with the
pgmpy adapter in the research code; this artifact keeps the fast mechanism
checks reproducible out of the box.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np


@dataclass
class DiscreteBN:
    """Discrete Bayesian network with exact joint enumeration.

    CPDs use the layout ``parents..., variable``.  For example, a binary child
    ``x`` with parents ``a,b`` has shape ``(card[a], card[b], card[x])``.
    """

    nodes: list[str]
    parents: dict[str, list[str]]
    cardinalities: dict[str, int]
    cpds: dict[str, np.ndarray]
    target: str
    observable: set[str] = field(default_factory=set)
    seed_value: int = 0

    def __post_init__(self) -> None:
        if not self.observable:
            self.observable = {node for node in self.nodes if node != self.target}
        self._rng = np.random.default_rng(self.seed_value)
        self._joint_cache: np.ndarray | None = None
        self._posterior_cache: dict[frozenset[tuple[str, int]], np.ndarray] = {}
        self._marginal_cache: dict[tuple[str, frozenset[tuple[str, int]]], np.ndarray] = {}
        for node in self.nodes:
            parent_cards = [self.cardinalities[p] for p in self.parents.get(node, [])]
            expected = tuple(parent_cards + [self.cardinalities[node]])
            if self.cpds[node].shape != expected:
                raise ValueError(f"CPD for {node} has shape {self.cpds[node].shape}; expected {expected}")
            if not np.allclose(self.cpds[node].sum(axis=-1), 1.0):
                raise ValueError(f"CPD for {node} is not normalized")

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_target_classes(self) -> int:
        return self.cardinalities[self.target]

    def seed(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def joint(self) -> np.ndarray:
        if self._joint_cache is not None:
            return self._joint_cache
        shape = tuple(self.cardinalities[node] for node in self.nodes)
        joint = np.ones(shape, dtype=float)
        idx = {node: i for i, node in enumerate(self.nodes)}
        ranges = [range(self.cardinalities[node]) for node in self.nodes]
        for assignment in itertools.product(*ranges):
            prob = 1.0
            for node in self.nodes:
                parent_values = tuple(assignment[idx[p]] for p in self.parents.get(node, []))
                prob *= float(self.cpds[node][parent_values + (assignment[idx[node]],)])
            joint[assignment] = prob
        self._joint_cache = joint
        return joint

    def _consistent_joint(self, observations: dict[str, int]) -> np.ndarray:
        joint = self.joint()
        idx = {node: i for i, node in enumerate(self.nodes)}
        mask = np.ones_like(joint, dtype=bool)
        for node, value in observations.items():
            axis = idx[node]
            for candidate in range(self.cardinalities[node]):
                if candidate == int(value):
                    continue
                slicer = [slice(None)] * self.n_nodes
                slicer[axis] = candidate
                mask[tuple(slicer)] = False
        return joint * mask

    def posterior(self, observations: dict[str, int]) -> np.ndarray:
        key = frozenset((k, int(v)) for k, v in observations.items())
        cached = self._posterior_cache.get(key)
        if cached is not None:
            return cached
        consistent = self._consistent_joint(observations)
        target_axis = self.nodes.index(self.target)
        axes = tuple(i for i in range(self.n_nodes) if i != target_axis)
        marginal = consistent.sum(axis=axes)
        total = float(marginal.sum())
        result = marginal / max(total, 1e-12)
        self._posterior_cache[key] = result
        return result

    def evidence_marginal(self, query: str, observations: dict[str, int]) -> np.ndarray:
        key = (query, frozenset((k, int(v)) for k, v in observations.items()))
        cached = self._marginal_cache.get(key)
        if cached is not None:
            return cached
        consistent = self._consistent_joint(observations)
        query_axis = self.nodes.index(query)
        axes = tuple(i for i in range(self.n_nodes) if i != query_axis)
        marginal = consistent.sum(axis=axes)
        total = float(marginal.sum())
        result = marginal / max(total, 1e-12)
        self._marginal_cache[key] = result
        return result

    def sample(self) -> dict[str, int]:
        state: dict[str, int] = {}
        for node in self.nodes:
            parent_values = tuple(state[p] for p in self.parents.get(node, []))
            probs = np.asarray(self.cpds[node][parent_values], dtype=float)
            probs = probs / max(float(probs.sum()), 1e-12)
            state[node] = int(self._rng.choice(len(probs), p=probs))
        return state
