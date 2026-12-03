"""Synthetic Bayesian networks for testing feature acquisition."""

from __future__ import annotations

import numpy as np

from .bn import DiscreteBN


def _binary_root(p_one: float = 0.5) -> np.ndarray:
    return np.asarray([1.0 - p_one, p_one], dtype=float)


def _binary_copy_cpd(parent_card: int, same_prob: float) -> np.ndarray:
    cpd = np.zeros((parent_card, 2), dtype=float)
    for parent in range(parent_card):
        bit = int(parent) % 2
        cpd[parent, bit] = same_prob
        cpd[parent, 1 - bit] = 1.0 - same_prob
    return cpd


def _noisy_xor_cpd(parent_card: int, copy_prob: float, bit_index: int = 0) -> np.ndarray:
    """CPD for child = selected target bit XOR previous bit with noise."""
    cpd = np.zeros((parent_card, 2, 2), dtype=float)
    for d_value in range(parent_card):
        d_bit = (int(d_value) >> bit_index) & 1
        for prev in range(2):
            expected = d_bit ^ int(prev)
            cpd[d_value, prev, expected] = copy_prob
            cpd[d_value, prev, 1 - expected] = 1.0 - copy_prob
    return cpd


def make_r4_parity(seed: int = 0) -> DiscreteBN:
    """Noisy four-class parity probe with marginal decoys."""

    nodes = ["d"]
    parents: dict[str, list[str]] = {"d": []}
    cardinalities: dict[str, int] = {"d": 4}
    cpds: dict[str, np.ndarray] = {"d": np.ones(4, dtype=float) / 4.0}

    for group in range(2):
        first = f"f{group}_0"
        nodes.append(first)
        parents[first] = []
        cardinalities[first] = 2
        cpds[first] = _binary_root()
        for idx in (1, 2):
            name = f"f{group}_{idx}"
            prev = f"f{group}_{idx - 1}"
            nodes.append(name)
            parents[name] = ["d", prev]
            cardinalities[name] = 2
            cpds[name] = _noisy_xor_cpd(4, 0.95, bit_index=group)

    for idx in range(4):
        name = f"z{idx}"
        nodes.append(name)
        parents[name] = ["d"]
        cardinalities[name] = 2
        cpd = np.zeros((4, 2), dtype=float)
        for d_value in range(4):
            d0 = int(d_value) & 1
            p_one = 0.55 if d0 else 0.45
            cpd[d_value] = [1.0 - p_one, p_one]
        cpds[name] = cpd

    return DiscreteBN(
        nodes=nodes,
        parents=parents,
        cardinalities=cardinalities,
        cpds=cpds,
        target="d",
        observable={n for n in nodes if n != "d"},
        seed_value=seed,
    )


def make_pair_probe(n_decoys: int = 4, seed: int = 0) -> DiscreteBN:
    """Binary target with a jointly informative pair and marginal decoys."""

    nodes = ["d", "c0", "c1"] + [f"z{i}" for i in range(n_decoys)]
    parents: dict[str, list[str]] = {"d": [], "c0": [], "c1": ["d", "c0"]}
    cardinalities = {node: 2 for node in nodes}
    cpds: dict[str, np.ndarray] = {
        "d": _binary_root(),
        "c0": _binary_root(),
        "c1": _noisy_xor_cpd(2, 0.9, bit_index=0),
    }
    for idx in range(n_decoys):
        name = f"z{idx}"
        parents[name] = ["d"]
        cpd = np.zeros((2, 2), dtype=float)
        cpd[0] = [0.55, 0.45]
        cpd[1] = [0.45, 0.55]
        cpds[name] = cpd
    return DiscreteBN(
        nodes=nodes,
        parents=parents,
        cardinalities=cardinalities,
        cpds=cpds,
        target="d",
        observable={n for n in nodes if n != "d"},
        seed_value=seed,
    )


def make_deep_chain(n_chain: int = 6, seed: int = 0) -> DiscreteBN:
    """Greedy-aligned Markov-chain control."""

    nodes = ["d"] + [f"x{i}" for i in range(1, n_chain + 1)]
    parents: dict[str, list[str]] = {"d": []}
    cardinalities = {node: 2 for node in nodes}
    cpds: dict[str, np.ndarray] = {"d": _binary_root()}
    parents["x1"] = ["d"]
    cpds["x1"] = _binary_copy_cpd(2, 0.85)
    for idx in range(2, n_chain + 1):
        name = f"x{idx}"
        prev = f"x{idx - 1}"
        parents[name] = [prev]
        cpds[name] = _binary_copy_cpd(2, 0.85)
    return DiscreteBN(
        nodes=nodes,
        parents=parents,
        cardinalities=cardinalities,
        cpds=cpds,
        target="d",
        observable={n for n in nodes if n != "d"},
        seed_value=seed,
    )


def make_strong_confounded(seed: int = 0) -> DiscreteBN:
    """Greedy-aligned confounding control with informative children."""

    nodes = ["h", "d", "x0", "x1", "x2", "s0", "s1", "s2"]
    parents: dict[str, list[str]] = {"h": [], "d": ["h"]}
    cardinalities = {node: 2 for node in nodes}
    cpds: dict[str, np.ndarray] = {
        "h": _binary_root(),
        "d": _binary_copy_cpd(2, 0.85),
    }
    for idx in range(3):
        child = f"x{idx}"
        sibling = f"s{idx}"
        parents[child] = ["d"]
        parents[sibling] = ["h"]
        cpds[child] = _binary_copy_cpd(2, 0.8)
        cpds[sibling] = _binary_copy_cpd(2, 0.8)
    return DiscreteBN(
        nodes=nodes,
        parents=parents,
        cardinalities=cardinalities,
        cpds=cpds,
        target="d",
        observable={n for n in nodes if n not in {"d", "h"}},
        seed_value=seed,
    )


BENCHMARKS = {
    "r4_parity": (make_r4_parity, 4),
    "pair_d3": (lambda seed=0: make_pair_probe(3, seed), 3),
    "pair_d4": (lambda seed=0: make_pair_probe(4, seed), 3),
    "pair_d6": (lambda seed=0: make_pair_probe(6, seed), 3),
    "deep_chain_n6": (make_deep_chain, 3),
    "strong_confounded": (make_strong_confounded, 3),
}
