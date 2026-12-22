"""Convert pgmpy networks to the categorical model used by the experiments."""

from __future__ import annotations
from typing import Optional

import numpy as np

from saci.envs.categorical_bn import CategoricalBN


def _topological_order(
    parents: dict[str, list[str]], all_nodes: list[str]
) -> list[str]:
    """Kahn's algorithm. Returns nodes in topological order."""
    # Build out-edges
    in_deg = {n: 0 for n in all_nodes}
    out_edges: dict[str, list[str]] = {n: [] for n in all_nodes}
    for n, pas in parents.items():
        in_deg[n] = len(pas)
        for p in pas:
            out_edges[p].append(n)
    queue = [n for n in all_nodes if in_deg[n] == 0]
    order = []
    while queue:
        n = queue.pop(0)
        order.append(n)
        for m in out_edges[n]:
            in_deg[m] -= 1
            if in_deg[m] == 0:
                queue.append(m)
    if len(order) != len(all_nodes):
        raise ValueError("DAG has cycles")
    return order


def from_pgmpy_bn(
    pgmpy_bn,
    target: str,
    observable: Optional[set[str]] = None,
    rng_seed: int = 0,
) -> CategoricalBN:
    """
    Convert a pgmpy DiscreteBayesianNetwork (or BayesianNetwork in older versions)
    into our CategoricalBN.

    Args:
        pgmpy_bn: a pgmpy network with .get_cpds() returning TabularCPDs
        target: name of the target node (the diagnostic variable)
        observable: set of observable node names; default = all nodes except target
    """
    # Build node list, parents, cardinalities, cpds in pgmpy's representation
    nodes_set = set(pgmpy_bn.nodes())
    cardinalities: dict[str, int] = {}
    parents_map: dict[str, list[str]] = {}
    cpds_array: dict[str, np.ndarray] = {}

    for node in nodes_set:
        cpd = pgmpy_bn.get_cpds(node)
        # cpd.values shape: (card[node], card[ev_0], card[ev_1], ...)
        # We want shape: (card[ev_0], ..., card[ev_n], card[node])
        ev = list(cpd.variables[1:])  # parents (variables[0] is the variable itself)
        # cpd.cardinality is a list/tuple like [card_var, card_ev0, card_ev1, ...]
        var_card = int(cpd.cardinality[0])
        ev_cards = [int(c) for c in cpd.cardinality[1:]]
        cardinalities[node] = var_card
        for e, ec in zip(ev, ev_cards):
            cardinalities[e] = ec  # may overwrite but should be consistent
        parents_map[node] = list(ev)
        # Reorder axes: pgmpy has values in order (var, ev_0, ev_1, ...)
        # We want (ev_0, ev_1, ..., var)
        v = np.asarray(cpd.values)  # shape (var_card, *ev_cards)
        # Move axis 0 to the end
        if v.ndim >= 1:
            v_reordered = np.moveaxis(v, 0, -1)
        else:
            v_reordered = v
        cpds_array[node] = v_reordered

    # Topological order
    nodes_list = _topological_order(parents_map, list(nodes_set))

    if observable is None:
        observable = nodes_set - {target}
    else:
        # Make sure target is excluded from observable
        observable = set(observable) - {target}

    # Verify shapes
    for v, arr in cpds_array.items():
        pa = parents_map.get(v, [])
        expected_shape = tuple([cardinalities[p] for p in pa] + [cardinalities[v]])
        assert arr.shape == expected_shape, (
            f"node {v}: got {arr.shape}, expected {expected_shape}"
        )

    bn = CategoricalBN(
        nodes=nodes_list,
        parents=parents_map,
        cardinalities=cardinalities,
        cpds=cpds_array,
        target=target,
        observable=observable,
    )
    bn.seed(rng_seed)
    return bn


# Cache pgmpy BN loads (parsing BIF files is slow — ~50ms-1s each)
_PGMPY_CACHE: dict = {}


def load_pgmpy_bn(
    name: str,
    target: Optional[str] = None,
    observable: Optional[set[str]] = None,
    rng_seed: int = 0,
) -> CategoricalBN:
    """
    Load a standard BN by name (asia, alarm, child, hepar2, pathfinder, ...).
    Auto-selects a sensible target if `target` is not provided.

    Caches the pgmpy load so repeated calls (within a training loop) are fast.
    Each call still returns a fresh CategoricalBN instance with its own RNG
    state and joint cache.
    """
    if name in _PGMPY_CACHE:
        pgmpy_bn = _PGMPY_CACHE[name]
    else:
        from pgmpy.utils import get_example_model

        pgmpy_bn = get_example_model(name)
        _PGMPY_CACHE[name] = pgmpy_bn

    if target is None:
        target = _default_target(name, pgmpy_bn)

    return from_pgmpy_bn(
        pgmpy_bn, target=target, observable=observable, rng_seed=rng_seed
    )


# ------- Target node defaults for common BNs -------
DEFAULT_TARGETS = {
    "asia": "lung",  # lung cancer (binary). Can also use "dysp"/"either".
    "cancer": "Cancer",
    "child": "Disease",  # the disease type (multi-class)
    "alarm": "DISCONNECT",
    "earthquake": "Burglary",  # binary
    "sachs": "Erk",
    "survey": "T",
    "insurance": "Accident",
    "hepar2": "ggtp",  # placeholder; will check actual node names
    "pathfinder": None,  # will detect at load time
}


def _default_target(name: str, pgmpy_bn) -> str:
    """Heuristic to pick a sensible diagnostic target."""
    if name in DEFAULT_TARGETS and DEFAULT_TARGETS[name] is not None:
        candidate = DEFAULT_TARGETS[name]
        if candidate in pgmpy_bn.nodes():
            return candidate
    # Fallback: pick the node with most parents (likely a "downstream" diagnosis)
    nodes = list(pgmpy_bn.nodes())
    best, best_npar = nodes[0], -1
    for n in nodes:
        cpd = pgmpy_bn.get_cpds(n)
        n_par = len(cpd.variables) - 1
        if n_par > best_npar:
            best, best_npar = n, n_par
    return best
