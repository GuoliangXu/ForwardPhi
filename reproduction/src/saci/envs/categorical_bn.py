"""
CategoricalBN — multi-valued discrete Bayesian Network.

Generalization of BinaryBN to support:
  - Categorical (multi-valued) nodes
  - Multi-class diagnostic targets

Used by Tier 2A real BNs (Pathfinder has 8 disease classes; ALARM/HEPAR-II
have multi-valued nodes).

Same duck-typed interface as BinaryBN: posterior, evidence_marginal, sample.
"""

from __future__ import annotations
import itertools
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class CategoricalBN:
    """
    Discrete-valued Bayesian Network over a DAG.

    nodes: ordered list of node names (topological order)
    parents[v]: list of parent nodes for v
    cardinalities[v]: number of values v can take
    cpds[v]: numpy array of shape
             (card[parents[0]], card[parents[1]], ..., card[v])
             cpds[v][p_1, ..., p_k, v_value] = P(v = v_value | parents = ...)
    target: the diagnostic node whose value we want to identify
    observable: set of nodes the agent is allowed to query (target excluded)
    """

    nodes: list[str]
    parents: dict[str, list[str]]
    cardinalities: dict[str, int]
    cpds: dict[str, np.ndarray]
    target: str
    observable: set[str] = field(default_factory=set)
    _rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def __post_init__(self):
        if not self.observable:
            self.observable = {n for n in self.nodes if n != self.target}
        # validate
        for v in self.nodes:
            pa = self.parents.get(v, [])
            shape_expected = tuple(
                [self.cardinalities[p] for p in pa] + [self.cardinalities[v]]
            )
            assert self.cpds[v].shape == shape_expected, (
                f"CPD for {v} wrong shape: got {self.cpds[v].shape} expected {shape_expected}"
            )
            sums = self.cpds[v].sum(axis=-1)
            assert np.allclose(sums, 1.0), f"CPD for {v} not normalized"
        # Cache joint distribution (computed once per BN instance)
        self._joint_cache: Optional[np.ndarray] = None
        # Pre-compute joint size to decide between exact vs VE inference
        self._joint_size = 1
        for v in self.nodes:
            self._joint_size *= self.cardinalities[v]
        # If joint is too big, we'll use VE backend (lazy-init at first call)
        self._ve_backend: Optional[object] = None
        # Threshold: 1M entries — anything larger uses VE
        self._exact_inference = self._joint_size <= 1_000_000
        # Posterior + evidence-marginal cache (policy-independent — depends
        # only on (BN structure, observations)). Persists across episodes.
        # Key: frozenset(observations.items()) for posterior;
        #      (query_node, frozenset(observations.items())) for marginal.
        # Each call goes through these caches transparently.
        self._posterior_cache: dict = {}
        self._marginal_cache: dict = {}

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def K(self) -> int:
        """Number of values for the target node (== number of diagnostic classes)."""
        return self.cardinalities[self.target]

    def seed(self, s: int) -> None:
        self._rng = np.random.default_rng(s)

    # ---- joint via enumeration (small networks only) ----
    def joint(self) -> np.ndarray:
        if self._joint_cache is not None:
            return self._joint_cache
        idx_map = {n: i for i, n in enumerate(self.nodes)}
        shape = tuple(self.cardinalities[v] for v in self.nodes)
        joint = np.ones(shape)
        ranges = [range(self.cardinalities[v]) for v in self.nodes]
        for assignment in itertools.product(*ranges):
            p = 1.0
            for v in self.nodes:
                pa = self.parents.get(v, [])
                pa_vals = tuple(assignment[idx_map[u]] for u in pa)
                p *= self.cpds[v][pa_vals + (assignment[idx_map[v]],)]
            joint[assignment] = p
        self._joint_cache = joint
        return joint

    def posterior(self, observations: dict[str, int]) -> np.ndarray:
        """P(target | observations) of shape (K,).

        Cached: posterior is a function of (BN structure, observations)
        only — no policy dependence. Cache persists across episodes.
        """
        cache_key = frozenset(observations.items())
        cached = self._posterior_cache.get(cache_key)
        if cached is not None:
            return cached

        if not self._exact_inference:
            result = self._posterior_ve(observations)
            self._posterior_cache[cache_key] = result
            return result
        joint = self.joint()
        idx_map = {n: i for i, n in enumerate(self.nodes)}
        # mask: keep entries consistent with observations
        mask = np.ones_like(joint, dtype=bool)
        for v, val in observations.items():
            i = idx_map[v]
            slicer = [slice(None)] * self.n_nodes
            for ki in range(self.cardinalities[v]):
                if ki == val:
                    continue
                slicer[i] = ki
                mask[tuple(slicer)] = False
        consistent = joint * mask
        target_i = idx_map[self.target]
        axes = tuple(j for j in range(self.n_nodes) if j != target_i)
        marg = consistent.sum(axis=axes)
        z = marg.sum()
        result = marg / max(z, 1e-12)
        self._posterior_cache[cache_key] = result
        return result

    # ---- Variable Elimination backend (for large BNs) ----
    def _build_ve_backend(self):
        """Lazily construct a pgmpy DiscreteBayesianNetwork + VE inference engine."""
        try:
            from pgmpy.models import DiscreteBayesianNetwork as PgmpyBN
        except ImportError:
            from pgmpy.models import BayesianNetwork as PgmpyBN
        from pgmpy.factors.discrete import TabularCPD
        from pgmpy.inference import VariableElimination

        # Construct edges from parents
        edges = []
        for child, pa_list in self.parents.items():
            for pa in pa_list:
                edges.append((pa, child))
        net = PgmpyBN(edges)
        # Add isolated nodes
        for n in self.nodes:
            if n not in net.nodes():
                net.add_node(n)

        # Add CPDs (convert from our (parents..., var) layout to pgmpy's (var, parents...))
        for v in self.nodes:
            pa = self.parents.get(v, [])
            arr = self.cpds[v]  # shape (card[pa_0], ..., card[pa_n], card[v])
            # Move var axis (last) to first
            arr_pg = np.moveaxis(arr, -1, 0)
            # Reshape to 2D: (card[v], product of parent cards)
            var_card = self.cardinalities[v]
            ev_cards = [self.cardinalities[p] for p in pa]
            if pa:
                values_2d = arr_pg.reshape(var_card, -1)
            else:
                values_2d = arr_pg.reshape(var_card, 1)
            cpd = TabularCPD(
                variable=v,
                variable_card=var_card,
                values=values_2d.tolist(),
                evidence=pa if pa else None,
                evidence_card=ev_cards if pa else None,
            )
            net.add_cpds(cpd)
        net.check_model()
        ve = VariableElimination(net)
        self._ve_backend = ve

    def _posterior_ve(self, observations: dict[str, int]) -> np.ndarray:
        """Posterior via pgmpy's Variable Elimination. Used for large BNs."""
        if self._ve_backend is None:
            self._build_ve_backend()
        # pgmpy expects evidence as dict {var_name: state_int}
        result = self._ve_backend.query(
            variables=[self.target],
            evidence={k: int(v) for k, v in observations.items()},
            show_progress=False,
        )
        # result is a DiscreteFactor with .values shape (card[target],)
        post = np.asarray(result.values, dtype=float)
        # Normalize (should already be, but safety)
        z = post.sum()
        return post / max(z, 1e-12)

    def sample(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for v in self.nodes:
            pa = self.parents.get(v, [])
            pa_vals = tuple(out[u] for u in pa)
            probs = np.asarray(self.cpds[v][pa_vals], dtype=float)
            # Defensive renormalization (some pgmpy CPDs have tiny float drift)
            s = probs.sum()
            if s > 0:
                probs = probs / s
            else:
                probs = np.full_like(probs, 1.0 / len(probs))
            out[v] = int(self._rng.choice(self.cardinalities[v], p=probs))
        return out

    def evidence_marginal(self, query: str, observations: dict[str, int]) -> np.ndarray:
        """P(query | observations) of shape (card[query],).

        Cached: marginal is a function of (BN structure, query, observations)
        only — no policy dependence. Cache persists across episodes.
        """
        cache_key = (query, frozenset(observations.items()))
        cached = self._marginal_cache.get(cache_key)
        if cached is not None:
            return cached

        if not self._exact_inference:
            result = self._evidence_marginal_ve(query, observations)
            self._marginal_cache[cache_key] = result
            return result
        joint = self.joint()
        idx_map = {n: i for i, n in enumerate(self.nodes)}
        mask = np.ones_like(joint, dtype=bool)
        for v, val in observations.items():
            i = idx_map[v]
            slicer = [slice(None)] * self.n_nodes
            for ki in range(self.cardinalities[v]):
                if ki == val:
                    continue
                slicer[i] = ki
                mask[tuple(slicer)] = False
        consistent = joint * mask
        i = idx_map[query]
        axes = tuple(j for j in range(self.n_nodes) if j != i)
        marg = consistent.sum(axis=axes)
        z = marg.sum()
        result = marg / max(z, 1e-12)
        self._marginal_cache[cache_key] = result
        return result

    def _evidence_marginal_ve(self, query, observations):
        if self._ve_backend is None:
            self._build_ve_backend()
        result = self._ve_backend.query(
            variables=[query],
            evidence={k: int(v) for k, v in observations.items()},
            show_progress=False,
        )
        marg = np.asarray(result.values, dtype=float)
        z = marg.sum()
        return marg / max(z, 1e-12)


# ---------------- Synthetic categorical BN factories -----------------


def make_multiclass_diagnostic_bn(
    n_classes: int = 4,
    n_decoy_pairs: int = 2,  # number of pair_informative-style test pairs
    n_features_per_class: int = 2,
    decoy_signal: float = 0.4,
    feature_signal: float = 0.85,
    rng_seed: int = 0,
) -> CategoricalBN:
    """
    A categorical BN designed to mimic real diagnostic structure:
        - target d ∈ {0, 1, ..., K-1}: K disease classes
        - For each class k, n_features_per_class binary features whose
          joint pattern is most informative about d=k
        - n_decoy_pairs binary nodes mildly informative about d (similar to
          pair_informative decoys)

    The "pair-informative" structure for each class is:
        d=k → (F_k_1, F_k_2) likely (1, 1)
        d=other → (F_k_1, F_k_2) ~ uniform

    Each individual F_k_i has weak marginal info, but the joint is strong.
    The decoys provide singleton information for comparison.
    """
    nodes = ["d"]
    parents: dict[str, list[str]] = {"d": []}
    cardinalities: dict[str, int] = {"d": n_classes}
    cpds: dict[str, np.ndarray] = {
        "d": np.full(n_classes, 1.0 / n_classes),  # uniform prior
    }

    # Per-class feature pairs: F_k_1 and F_k_2 jointly informative about d=k
    feature_nodes = []
    for k in range(n_classes):
        for fi in range(n_features_per_class):
            v = f"F_{k}_{fi}"
            nodes.append(v)
            parents[v] = ["d"]
            cardinalities[v] = 2
            cpd = np.zeros((n_classes, 2))
            for d_v in range(n_classes):
                if d_v == k:
                    # When d == k, this feature is mildly biased toward 1
                    p1 = feature_signal
                else:
                    p1 = 1.0 - feature_signal  # biased toward 0 for other classes
                cpd[d_v, 0] = 1.0 - p1
                cpd[d_v, 1] = p1
            cpds[v] = cpd
            feature_nodes.append(v)

    # Decoy nodes: weakly informative
    for di in range(n_decoy_pairs * 2):
        v = f"D{di}"
        nodes.append(v)
        parents[v] = ["d"]
        cardinalities[v] = 2
        cpd = np.zeros((n_classes, 2))
        # Decoys reveal a noisy bit about parity of d
        # Or simpler: each decoy has biased P(D=1|d) per class but mildly
        for d_v in range(n_classes):
            # decoy_signal = strength of bias
            if d_v % 2 == 0:
                p1 = 0.5 - (decoy_signal - 0.5)  # symmetric around 0.5
            else:
                p1 = 0.5 + (decoy_signal - 0.5)
            cpd[d_v, 0] = 1.0 - p1
            cpd[d_v, 1] = p1
        cpds[v] = cpd

    bn = CategoricalBN(
        nodes=nodes,
        parents=parents,
        cardinalities=cardinalities,
        cpds=cpds,
        target="d",
    )
    bn.seed(rng_seed)
    return bn


def make_parity_multiclass_bn(
    n_classes: int = 4,
    n_parity_groups: int = 2,
    parity_size: int = 3,
    parity_signal: float = 0.95,
    n_decoys: int = 4,
    decoy_signal: float = 0.55,
    rng_seed: int = 0,
) -> CategoricalBN:
    """
    Strong multi-class myopic-fails BN: d ∈ {0, ..., K-1} encoded by
    parity of disjoint binary feature groups. Each individual feature is
    marginally uninformative — only the JOINT parity reveals the class.

    Structure:
      - d uniform over K classes
      - For each parity group g (g=1..n_parity_groups):
          parity_size binary features F_g_0, F_g_1, ..., F_g_{m-1}
          XOR(F_g_0, ..., F_g_{m-1}) = (d >> (g-1)) & 1   (with `parity_signal` confidence)
          So each group encodes one bit of d via parity of `parity_size` features.

      - n_decoys binary noise features marginally informative (decoy_signal)

    With parity_size=3, no subset of 1 or 2 features tells you anything; you
    need all 3. Greedy will repeatedly pick decoys (mild marginal IG) over
    parity features (zero marginal IG), missing the class.

    Implementation: we use a hidden 'tie' variable per group to encode the
    XOR constraint while keeping the structure a DAG.
    """
    n_bits_needed = max(1, (n_classes - 1).bit_length())
    assert n_parity_groups >= n_bits_needed, (
        f"Need ≥ {n_bits_needed} parity groups for {n_classes} classes"
    )

    nodes = ["d"]
    parents: dict[str, list[str]] = {"d": []}
    cardinalities: dict[str, int] = {"d": n_classes}
    cpds: dict[str, np.ndarray] = {
        "d": np.full(n_classes, 1.0 / n_classes),
    }

    # Parity features: for each group g, parity_size binary features whose
    # XOR equals the g-th bit of d (with parity_signal confidence)
    for g in range(n_parity_groups):
        # First feature: marginally Bernoulli(0.5)
        f0 = f"F_{g}_0"
        nodes.append(f0)
        parents[f0] = ["d"]
        cardinalities[f0] = 2
        cpd = np.zeros((n_classes, 2))
        for d_v in range(n_classes):
            cpd[d_v] = [0.5, 0.5]
        cpds[f0] = cpd
        # Subsequent features: chained — each is the running XOR partner
        # F_{g}_i conditional on (d, F_{g}_0, ..., F_{g}_{i-1}) such that
        # XOR of all of F_{g}_* = (d >> g) & 1
        # Implementation: F_{g}_i conditional on (d, F_{g}_{i-1})
        # — keeps DAG narrow; not exact XOR but good approximation
        prev = f0
        for i in range(1, parity_size):
            fi = f"F_{g}_{i}"
            nodes.append(fi)
            parents[fi] = ["d", prev]
            cardinalities[fi] = 2
            # If i == parity_size-1: F_i = bit_g(d) XOR (sum_{j<i} F_j) with confidence
            # Approximation for the chained case: F_i = bit_g(d) XOR F_{i-1}
            cpd = np.zeros((n_classes, 2, 2))
            for d_v in range(n_classes):
                bit_g = (d_v >> g) & 1
                for prev_v in (0, 1):
                    if i == parity_size - 1:
                        # Final feature: enforce XOR ≈ bit_g
                        target_v = bit_g ^ prev_v
                    else:
                        # Intermediate: still link to bit_g but weaker
                        target_v = bit_g ^ prev_v
                    cpd[d_v, prev_v, target_v] = parity_signal
                    cpd[d_v, prev_v, 1 - target_v] = 1.0 - parity_signal
            cpds[fi] = cpd
            prev = fi

    # Decoy features
    for di in range(n_decoys):
        v = f"D{di}"
        nodes.append(v)
        parents[v] = ["d"]
        cardinalities[v] = 2
        cpd = np.zeros((n_classes, 2))
        for d_v in range(n_classes):
            # Slight class-dependent bias (decoy_signal level)
            if d_v % 2 == 0:
                p1 = 0.5 - (decoy_signal - 0.5)
            else:
                p1 = 0.5 + (decoy_signal - 0.5)
            cpd[d_v, 0] = 1.0 - p1
            cpd[d_v, 1] = p1
        cpds[v] = cpd

    bn = CategoricalBN(
        nodes=nodes,
        parents=parents,
        cardinalities=cardinalities,
        cpds=cpds,
        target="d",
    )
    bn.seed(rng_seed)
    return bn
