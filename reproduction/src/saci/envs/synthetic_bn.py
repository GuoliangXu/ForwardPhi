"""Binary Bayesian networks with exact posterior inference on small graphs."""

from __future__ import annotations
import itertools
from dataclasses import dataclass, field
from typing import Optional

import networkx as nx
import numpy as np


@dataclass
class BinaryBN:
    """
    Binary-valued Bayesian Network over a DAG.

    nodes: ordered list of node names (topological order)
    parents[v]: list of parent nodes for v
    cpds[v]: numpy array of shape (2,) * (len(parents)+1)
             cpds[v][p_1, ..., p_k, v_value] = P(v=v_value | parents=p_1,...,p_k)
    target: the diagnostic node whose value we want to identify
    observable: set of nodes the agent is allowed to query
    """

    nodes: list[str]
    parents: dict[str, list[str]]
    cpds: dict[str, np.ndarray]
    target: str
    observable: set[str] = field(default_factory=set)
    _rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def __post_init__(self):
        if not self.observable:
            self.observable = {n for n in self.nodes if n != self.target}
        # validate
        for v in self.nodes:
            shape_expected = tuple([2] * (len(self.parents.get(v, [])) + 1))
            assert self.cpds[v].shape == shape_expected, f"CPD for {v} wrong shape"
            # rows sum to 1 along the v axis (last axis)
            sums = self.cpds[v].sum(axis=-1)
            assert np.allclose(sums, 1.0), f"CPD for {v} not normalized"
        # Cache joint distribution (computed once per BN instance)
        self._joint_cache: Optional[np.ndarray] = None
        # Posterior/marginal cache (policy-independent, persists across episodes)
        self._posterior_cache: dict = {}
        self._marginal_cache: dict = {}

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def K(self) -> int:
        """Number of target classes (always 2 for binary)."""
        return 2

    @property
    def cardinalities(self) -> dict[str, int]:
        return {n: 2 for n in self.nodes}

    def seed(self, s: int) -> None:
        self._rng = np.random.default_rng(s)

    # -- joint distribution via enumeration -------------------------------
    def joint(self) -> np.ndarray:
        """Return joint P(X_1, ..., X_n) as ndarray of shape (2,)*n."""
        if self._joint_cache is not None:
            return self._joint_cache
        joint = np.ones((2,) * self.n_nodes)
        idx_map = {n: i for i, n in enumerate(self.nodes)}
        for assignment in itertools.product([0, 1], repeat=self.n_nodes):
            p = 1.0
            for v in self.nodes:
                pa = self.parents.get(v, [])
                pa_vals = tuple(assignment[idx_map[u]] for u in pa)
                p *= self.cpds[v][pa_vals + (assignment[idx_map[v]],)]
            joint[assignment] = p
        self._joint_cache = joint
        return joint

    def posterior(self, observations: dict[str, int]) -> np.ndarray:
        """P(target | observations) returned as length-2 array.

        Cached: policy-independent, persists across episodes.
        """
        cache_key = frozenset(observations.items())
        cached = self._posterior_cache.get(cache_key)
        if cached is not None:
            return cached
        joint = self.joint()
        idx_map = {n: i for i, n in enumerate(self.nodes)}
        # marginalize: keep only entries consistent with observations
        mask = np.ones_like(joint, dtype=bool)
        for v, val in observations.items():
            i = idx_map[v]
            slicer = [slice(None)] * self.n_nodes
            slicer[i] = 1 - val  # entries inconsistent with v=val
            mask[tuple(slicer)] = False
        consistent = joint * mask
        # marginalize to target
        target_i = idx_map[self.target]
        # sum over all axes except target
        axes = tuple(i for i in range(self.n_nodes) if i != target_i)
        marg = consistent.sum(axis=axes)
        z = marg.sum()
        result = marg / max(z, 1e-12)
        self._posterior_cache[cache_key] = result
        return result

    # -- sampling --------------------------------------------------------
    def sample(self) -> dict[str, int]:
        """Sample a joint assignment in topological order."""
        out = {}
        for v in self.nodes:
            pa = self.parents.get(v, [])
            pa_vals = tuple(out[u] for u in pa)
            p_v_eq_1 = self.cpds[v][pa_vals + (1,)]
            out[v] = int(self._rng.random() < p_v_eq_1)
        return out

    # -- evidence prediction (used for info gain) ------------------------
    def evidence_marginal(self, query: str, observations: dict[str, int]) -> np.ndarray:
        """P(query | observations) returned as length-2 array.

        Cached: policy-independent, persists across episodes.
        """
        cache_key = (query, frozenset(observations.items()))
        cached = self._marginal_cache.get(cache_key)
        if cached is not None:
            return cached
        joint = self.joint()
        idx_map = {n: i for i, n in enumerate(self.nodes)}
        mask = np.ones_like(joint, dtype=bool)
        for v, val in observations.items():
            i = idx_map[v]
            slicer = [slice(None)] * self.n_nodes
            slicer[i] = 1 - val
            mask[tuple(slicer)] = False
        consistent = joint * mask
        i = idx_map[query]
        axes = tuple(j for j in range(self.n_nodes) if j != i)
        marg = consistent.sum(axis=axes)
        z = marg.sum()
        result = marg / max(z, 1e-12)
        self._marginal_cache[cache_key] = result
        return result


# ----------------- BN factory functions ---------------------------------


def make_chain_bn(
    n_chain: int = 5, signal: float = 0.7, noise: float = 0.5, rng_seed: int = 0
) -> BinaryBN:
    """
    Build a chain: d -> X_1 -> X_2 -> ... -> X_n (n = n_chain)
    P(X_1 = 1 | d=1) = signal, P(X_1 = 1 | d=0) = 1 - signal
    P(X_{i+1} = 1 | X_i = 1) = signal' (decays with depth via 'noise')
    """
    nodes = ["d"] + [f"X{i}" for i in range(1, n_chain + 1)]
    parents = {"d": []}
    cpds = {"d": np.array([0.5, 0.5])}  # uniform prior on d
    cpds["X1"] = np.zeros((2, 2))
    cpds["X1"][0, 0] = signal  # d=0: P(X1=0)=signal
    cpds["X1"][0, 1] = 1.0 - signal  # P(X1=1|d=0)=1-signal
    cpds["X1"][1, 0] = 1.0 - signal
    cpds["X1"][1, 1] = signal
    parents["X1"] = ["d"]
    for i in range(1, n_chain):
        v = f"X{i + 1}"
        prev = f"X{i}"
        parents[v] = [prev]
        # Each link decays signal slightly toward 0.5
        link_signal = max(noise, signal - 0.05 * i)
        cpd = np.zeros((2, 2))
        cpd[0, 0] = link_signal
        cpd[0, 1] = 1.0 - link_signal
        cpd[1, 0] = 1.0 - link_signal
        cpd[1, 1] = link_signal
        cpds[v] = cpd
    bn = BinaryBN(nodes=nodes, parents=parents, cpds=cpds, target="d")
    bn.seed(rng_seed)
    return bn


def make_diamond_bn(rng_seed: int = 0) -> BinaryBN:
    """
    A diamond: d -> A, d -> B, A -> C, B -> C
    Each individual A,B,C is moderately informative;
    but C concentrates info from both A and B.
    """
    nodes = ["d", "A", "B", "C"]
    parents = {"d": [], "A": ["d"], "B": ["d"], "C": ["A", "B"]}
    cpds = {
        "d": np.array([0.5, 0.5]),
        "A": np.array([[0.7, 0.3], [0.3, 0.7]]),  # P(A|d)
        "B": np.array([[0.7, 0.3], [0.3, 0.7]]),
        "C": np.zeros((2, 2, 2)),
    }
    # P(C | A, B): C tends to match XOR(A,B) under d=1, AND under d=0
    # We design so that C is highly informative if both A, B observed
    cpds["C"][0, 0, 0] = 0.9  # A=0,B=0 -> C=0 with 0.9
    cpds["C"][0, 0, 1] = 0.1
    cpds["C"][0, 1, 0] = 0.5
    cpds["C"][0, 1, 1] = 0.5
    cpds["C"][1, 0, 0] = 0.5
    cpds["C"][1, 0, 1] = 0.5
    cpds["C"][1, 1, 0] = 0.1
    cpds["C"][1, 1, 1] = 0.9
    bn = BinaryBN(nodes=nodes, parents=parents, cpds=cpds, target="d")
    bn.seed(rng_seed)
    return bn


def make_tree_bn(
    depth: int = 3, branching: int = 2, signal: float = 0.7, rng_seed: int = 0
) -> BinaryBN:
    """
    Tree with d at root, branching factor `branching`, depth `depth`.
    All leaves observable.
    """
    nodes = ["d"]
    parents: dict[str, list[str]] = {"d": []}
    cpds: dict[str, np.ndarray] = {"d": np.array([0.5, 0.5])}

    # BFS construction
    frontier = ["d"]
    next_id = 0
    for _depth in range(depth):
        new_frontier = []
        for parent in frontier:
            for _b in range(branching):
                nm = f"v{next_id}"
                next_id += 1
                nodes.append(nm)
                parents[nm] = [parent]
                cpd = np.zeros((2, 2))
                cpd[0, 0] = signal
                cpd[0, 1] = 1.0 - signal
                cpd[1, 0] = 1.0 - signal
                cpd[1, 1] = signal
                cpds[nm] = cpd
                new_frontier.append(nm)
        frontier = new_frontier
    bn = BinaryBN(nodes=nodes, parents=parents, cpds=cpds, target="d")
    bn.seed(rng_seed)
    return bn


def make_pair_informative_bn(
    n_decoys: int = 4,
    decoy_signal: float = 0.55,
    pair_signal: float = 0.95,
    rng_seed: int = 0,
) -> BinaryBN:
    """
    Construction designed so that myopic greedy is suboptimal.

    Structure:
        d  ->  H1, H2     (key pair)
        d  ->  D1, ..., Dk (decoys with weak marginal info)

    Decoys' P(D_i = 1 | d=1) = decoy_signal (default 0.55) -> mild marginal info
    Each H_i's CPD designed so P(H_i = 1 | d=1) = 0.5 marginally
        (no marginal info!) but P(H_1=1, H_2=1 | d=1) >> P(H_1=1, H_2=1 | d=0).

    To achieve marginal-uninformative + joint-informative, we use:
        d=0: H1, H2 ~ independent Bernoulli(0.5)  -> P(H1=1,H2=1) = 0.25
        d=1: H1, H2 strongly correlated:
              P(H1=H2 | d=1) = pair_signal (default 0.95)
              P(H1=1, H2=1 | d=1) = 0.5 * pair_signal = 0.475
              P(H1=0, H2=0 | d=1) = 0.5 * pair_signal = 0.475
              P(H1!=H2 | d=1) = 1 - pair_signal = 0.05
        Marginal: P(H_i = 1 | d=1) = 0.5 = P(H_i = 1 | d=0). MARGINALLY UNINFORMATIVE.
        Joint: P(H1=H2 | d=1) = 0.95 vs P(H1=H2 | d=0) = 0.5.
               JOINTLY HIGHLY INFORMATIVE.

    Greedy will rank H1 = H2 = uninformative and pick a Decoy first.
    Optimal: H1 then H2 (or H2 then H1) — the "joint" payoff requires both.

    Note: In a pure DAG with d as common parent, H1 ⊥ H2 | d, but the
    *correlation conditional on d* differs between d=0 and d=1, which we
    encode by introducing a hidden 'tie' node. Implemented as:

        d -> tie (binary, P(tie=1|d=1)=pair_signal, P(tie=1|d=0)=0.5)
        d, tie -> H1
        d, tie -> H2
    such that when tie=1, H1 and H2 are forced equal; when tie=0, they're random.
    """
    nodes = ["d", "tie", "H1", "H2"] + [f"D{i + 1}" for i in range(n_decoys)]
    parents = {"d": [], "tie": ["d"]}
    cpds = {
        "d": np.array([0.5, 0.5]),
        "tie": np.zeros((2, 2)),
    }
    # Make tie strongly anti-correlated with d:
    #   d=0 -> tie unlikely (most of the time H1, H2 independent)
    #   d=1 -> tie likely (most of the time H1 == H2)
    # This way joint H1=H2 is highly informative about d.
    cpds["tie"][0, 0] = pair_signal  # d=0: tie=0 (untied) likely
    cpds["tie"][0, 1] = 1.0 - pair_signal
    cpds["tie"][1, 0] = 1.0 - pair_signal
    cpds["tie"][1, 1] = pair_signal  # d=1: tie=1 (tied) likely

    # H1, H2: parents are (d, tie). When tie=1, H1=H2 (forced). When tie=0, random.
    # We encode "forced equal" by P(H1=1 | d=*, tie=1) = 0.5 (uniform), but H2
    # is then deterministically equal to H1 conditional on tie. To keep DAG
    # correctness, use this construction:
    #   P(H1 = 1 | d, tie) = 0.5 always (uniform marginal)
    #   P(H2 = 1 | d, tie) depends on H1 (but H1 not parent of H2 to keep
    #   simple structure). Simplest valid encoding:
    #     parent(H1) = (d, tie); parent(H2) = (d, tie); both ~ Bernoulli(0.5)
    #   This loses the "tie" effect though.
    # Proper construction: parent(H2) = (d, tie, H1)
    parents["H1"] = ["d", "tie"]
    parents["H2"] = ["d", "tie", "H1"]

    cpds["H1"] = np.zeros((2, 2, 2))
    # P(H1=1 | d=*, tie=*) = 0.5 (uniform, independent of d/tie marginally)
    cpds["H1"][:, :, 0] = 0.5
    cpds["H1"][:, :, 1] = 0.5

    cpds["H2"] = np.zeros((2, 2, 2, 2))
    # H2 conditional on (d, tie, H1):
    #   tie=1 (forced equal): H2 = H1 deterministically
    #   tie=0: H2 ~ Bernoulli(0.5)
    for d_v in (0, 1):
        for tie_v in (0, 1):
            for h1_v in (0, 1):
                if tie_v == 1:
                    # H2 = H1 deterministically
                    cpds["H2"][d_v, tie_v, h1_v, h1_v] = 1.0
                    cpds["H2"][d_v, tie_v, h1_v, 1 - h1_v] = 0.0
                else:
                    cpds["H2"][d_v, tie_v, h1_v, 0] = 0.5
                    cpds["H2"][d_v, tie_v, h1_v, 1] = 0.5

    # Decoys: marginally informative but weakly
    for i in range(n_decoys):
        nm = f"D{i + 1}"
        parents[nm] = ["d"]
        cpd = np.zeros((2, 2))
        cpd[0, 0] = decoy_signal  # P(D=0|d=0)
        cpd[0, 1] = 1.0 - decoy_signal
        cpd[1, 0] = 1.0 - decoy_signal
        cpd[1, 1] = decoy_signal  # P(D=1|d=1)
        cpds[nm] = cpd

    # 'tie' is hidden -- agent cannot query it
    observable = {"H1", "H2"} | {f"D{i + 1}" for i in range(n_decoys)}

    bn = BinaryBN(
        nodes=nodes,
        parents=parents,
        cpds=cpds,
        target="d",
        observable=observable,
    )
    bn.seed(rng_seed)
    return bn


def make_deep_chain_bn(
    n_chain: int = 10, signal: float = 0.65, rng_seed: int = 0
) -> BinaryBN:
    """
    Long causal chain d -> X_1 -> X_2 -> ... -> X_n with **signal decay**.

    Each link's signal stays constant (no decay over depth) so that:
        - X_1 is most informative (closest to d)
        - X_2 is somewhat informative (linked through X_1 to d)
        - ...
        - X_n is faintly informative

    With small budget, greedy will pick X_1 (highest marginal IG).
    Non-myopic strategy: pick X_1 + (X_3 or higher) to "triangulate" if budget allows.
    For chain BN, greedy is asymptotically optimal — included as null/sanity case.
    """
    nodes = ["d"] + [f"X{i}" for i in range(1, n_chain + 1)]
    parents = {"d": []}
    cpds = {"d": np.array([0.5, 0.5])}
    parents["X1"] = ["d"]
    cpd1 = np.zeros((2, 2))
    cpd1[0, 0] = signal
    cpd1[0, 1] = 1.0 - signal
    cpd1[1, 0] = 1.0 - signal
    cpd1[1, 1] = signal
    cpds["X1"] = cpd1
    for i in range(1, n_chain):
        v = f"X{i + 1}"
        prev = f"X{i}"
        parents[v] = [prev]
        cpd = np.zeros((2, 2))
        cpd[0, 0] = signal
        cpd[0, 1] = 1.0 - signal
        cpd[1, 0] = 1.0 - signal
        cpd[1, 1] = signal
        cpds[v] = cpd
    bn = BinaryBN(nodes=nodes, parents=parents, cpds=cpds, target="d")
    bn.seed(rng_seed)
    return bn


def make_confounded_bn(
    rng_seed: int = 0, confound_strength: float = 0.85, true_signal: float = 0.7
) -> BinaryBN:
    """
    Confounded structure with hidden confounder C:
        C -> d
        C -> S1 (S1 looks correlated with d but actually isn't a cause)
        d -> X1, X2 (true causes / observable consequences of d)
    Observable: {S1, X1, X2}
    Non-observable: {C}

    Greedy picks S1 first (because S1 ⫫ d marginally is FALSE — confounded
    signal). But conditioning on (X1, X2) dominates because they are TRUE
    descendants of d.

    Optimal non-myopic: skip S1, query X1 + X2.
    """
    nodes = ["C", "d", "S1", "X1", "X2"]
    parents = {
        "C": [],
        "d": ["C"],
        "S1": ["C"],
        "X1": ["d"],
        "X2": ["d"],
    }
    cpds = {
        "C": np.array([0.5, 0.5]),
        "d": np.zeros((2, 2)),  # P(d | C)
        "S1": np.zeros((2, 2)),  # P(S1 | C)
        "X1": np.zeros((2, 2)),  # P(X1 | d)
        "X2": np.zeros((2, 2)),  # P(X2 | d)
    }
    # P(d | C): C strongly determines d
    cpds["d"][0, 0] = confound_strength
    cpds["d"][0, 1] = 1.0 - confound_strength
    cpds["d"][1, 0] = 1.0 - confound_strength
    cpds["d"][1, 1] = confound_strength
    # P(S1 | C): also strongly determined by C — so S1 looks like a causal proxy
    # for d but is actually a sibling.
    cpds["S1"][0, 0] = confound_strength
    cpds["S1"][0, 1] = 1.0 - confound_strength
    cpds["S1"][1, 0] = 1.0 - confound_strength
    cpds["S1"][1, 1] = confound_strength
    # P(X1, X2 | d): genuine causal signals
    cpds["X1"][0, 0] = true_signal
    cpds["X1"][0, 1] = 1.0 - true_signal
    cpds["X1"][1, 0] = 1.0 - true_signal
    cpds["X1"][1, 1] = true_signal
    cpds["X2"][0, 0] = true_signal
    cpds["X2"][0, 1] = 1.0 - true_signal
    cpds["X2"][1, 0] = 1.0 - true_signal
    cpds["X2"][1, 1] = true_signal

    observable = {"S1", "X1", "X2"}
    bn = BinaryBN(
        nodes=nodes,
        parents=parents,
        cpds=cpds,
        target="d",
        observable=observable,
    )
    bn.seed(rng_seed)
    return bn


def make_strong_confounded_bn(
    n_spurious: int = 3,
    n_true_causes: int = 3,
    confound_strength: float = 0.85,
    true_signal: float = 0.7,
    rng_seed: int = 0,
) -> BinaryBN:
    """
    Multi-sibling confounder benchmark for SCM-CCA Strategy B.

    Structure (single shared confounder L, multiple spurious siblings):
      L (latent, not observable)
        ├── d   (target)
        ├── S_0 (observable spurious sibling 1)
        ├── ...
        └── S_{n_spurious-1}
      d
        ├── X_0 (observable true cause)
        ├── ...
        └── X_{n_true_causes-1}

    Properties:
      - Each S_i and d share the common cause L, so I(d ; S_i) > 0
        marginally — greedy VOI sees them as informative.
      - But d-separation: S_i ⫫ d | (X_*, L). Once L is observed (or
        marginalised over) and the X_* are observed, S_i is redundant.
      - True causes X_j carry causal info that no other observation
        replicates.

    Why this is a Strategy B stress test:
      - Vanilla GRPO returns have high variance: trajectories that
        query all S have high per-step IG but commit on a noisy
        posterior; trajectories that query all X have lower per-step IG
        but commit accurately. The trajectory return signal is correlated
        with which observables get queried — this state-dependent
        variance is exactly what the SCM-grounded counterfactual baseline
        analytically cancels (Theorem T4).

    Note: BinaryBN restricts each node to its declared parent set; here
    we keep d's only parent as L and pass spurious siblings through L
    too. So the DAG has L as a hub and d, S_*, X_* as descendants:
        L → d → X_j
        L → S_i
    """
    nodes = ["L"]
    parents: dict[str, list[str]] = {"L": []}
    cpds: dict[str, np.ndarray] = {"L": np.array([0.5, 0.5])}

    # Target d depends on L (confounded path)
    nodes.append("d")
    parents["d"] = ["L"]
    cpd_d = np.zeros((2, 2))
    cpd_d[0, 0] = confound_strength
    cpd_d[0, 1] = 1.0 - confound_strength
    cpd_d[1, 0] = 1.0 - confound_strength
    cpd_d[1, 1] = confound_strength
    cpds["d"] = cpd_d

    # Spurious siblings: each S_i depends on L (sibling of d)
    for i in range(n_spurious):
        s = f"S{i}"
        nodes.append(s)
        parents[s] = ["L"]
        cpd_s = np.zeros((2, 2))
        cpd_s[0, 0] = confound_strength
        cpd_s[0, 1] = 1.0 - confound_strength
        cpd_s[1, 0] = 1.0 - confound_strength
        cpd_s[1, 1] = confound_strength
        cpds[s] = cpd_s

    # True causes X_j: d → X_j
    for j in range(n_true_causes):
        x = f"X{j}"
        nodes.append(x)
        parents[x] = ["d"]
        cpd_x = np.zeros((2, 2))
        cpd_x[0, 0] = true_signal
        cpd_x[0, 1] = 1.0 - true_signal
        cpd_x[1, 0] = 1.0 - true_signal
        cpd_x[1, 1] = true_signal
        cpds[x] = cpd_x

    observable = {f"S{i}" for i in range(n_spurious)} | {
        f"X{j}" for j in range(n_true_causes)
    }
    bn = BinaryBN(
        nodes=nodes,
        parents=parents,
        cpds=cpds,
        target="d",
        observable=observable,
    )
    bn.seed(rng_seed)
    return bn


def to_networkx(bn: BinaryBN) -> nx.DiGraph:
    g = nx.DiGraph()
    for v in bn.nodes:
        g.add_node(v)
    for v, pa in bn.parents.items():
        for u in pa:
            g.add_edge(u, v)
    return g
