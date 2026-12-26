"""Evaluate direct acquisition rules and trained policies on synthetic and public networks."""

from __future__ import annotations

import argparse
import math
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO))

from experiments.benchmarks import BENCHES  # noqa: E402
from experiments.policies import build_specs  # noqa: E402
from saci.agents.base import BaseAgent  # noqa: E402
from saci.envs.pgmpy_adapter import load_pgmpy_bn  # noqa: E402
from saci.inference.info_gain import entropy, expected_info_gain_query  # noqa: E402


warnings.filterwarnings("ignore", category=ConvergenceWarning)


_OBS_SUBSET_CACHE: dict[tuple[str, str | None, int], tuple[str, ...]] = {}
_EXPANDED_SPECS = None


def _ranked_observable_subset(
    name: str,
    target: str | None,
    n_observable: int,
) -> tuple[str, ...]:
    key = (name, target, n_observable)
    cached = _OBS_SUBSET_CACHE.get(key)
    if cached is not None:
        return cached
    bn = load_pgmpy_bn(name, target=target)
    rows = []
    for v in sorted(bn.observable):
        try:
            score = float(expected_info_gain_query(bn, {}, v))
        except Exception:
            score = -1.0
        rows.append((score, v))
    rows.sort(reverse=True)
    selected = tuple(v for _, v in rows[: min(n_observable, len(rows))])
    _OBS_SUBSET_CACHE[key] = selected
    return selected


def pgmpy_subset_factory(
    name: str,
    *,
    target: str | None = None,
    n_observable: int = 12,
):
    def factory():
        selected = _ranked_observable_subset(name, target, n_observable)
        return load_pgmpy_bn(name, target=target, observable=set(selected))

    factory.__name__ = f"{name}_top{n_observable}"
    return factory


EXTRA_REAL_BENCHES = {
    "insurance_top12": dict(
        factory=pgmpy_subset_factory("insurance", target="Accident", n_observable=12),
        budget=4,
        eval_seed=750_000,
    ),
    "alarm_top12": dict(
        factory=pgmpy_subset_factory("alarm", target="DISCONNECT", n_observable=12),
        budget=4,
        eval_seed=751_000,
    ),
    "win95pts_top12": dict(
        factory=pgmpy_subset_factory("win95pts", n_observable=12),
        budget=4,
        eval_seed=752_000,
    ),
    "hailfinder_top12": dict(
        factory=pgmpy_subset_factory("hailfinder", n_observable=12),
        budget=4,
        eval_seed=753_000,
    ),
}


def get_expanded_specs():
    global _EXPANDED_SPECS
    if _EXPANDED_SPECS is None:
        _EXPANDED_SPECS = build_specs()
    return _EXPANDED_SPECS


def get_bench_cfg(bench: str) -> dict:
    expanded = get_expanded_specs()
    if bench in expanded:
        spec = expanded[bench]
        return dict(
            factory=spec.factory,
            budget=spec.budget,
            eval_seed=spec.eval_seed,
        )
    if bench in BENCHES:
        return BENCHES[bench]
    if bench in EXTRA_REAL_BENCHES:
        return EXTRA_REAL_BENCHES[bench]
    raise KeyError(
        f"Unknown benchmark {bench}. Known: "
        f"{sorted(set(BENCHES) | set(EXTRA_REAL_BENCHES) | set(expanded))}"
    )


def parse_csv(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def t_critical_95(n: int) -> float:
    table = {
        1: float("nan"),
        2: 12.706,
        3: 4.303,
        4: 3.182,
        5: 2.776,
        6: 2.571,
        7: 2.447,
        8: 2.365,
        9: 2.306,
        10: 2.262,
    }
    return table.get(n, 1.96)


def cardinality(bn, variable: str) -> int:
    if hasattr(bn, "cardinalities"):
        return int(bn.cardinalities[variable])
    return 2


def observable_list(bn) -> list[str]:
    return sorted(bn.observable)


def sample_bn_dataset(
    bn_factory, n: int, seed: int
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, int]]:
    bn = bn_factory()
    obs = observable_list(bn)
    cards = {v: cardinality(bn, v) for v in obs}
    X = np.zeros((n, len(obs)), dtype=np.int16)
    y = np.zeros(n, dtype=np.int64)
    for i in range(n):
        bn.seed(seed + i)
        sample = bn.sample()
        X[i] = [int(sample[v]) for v in obs]
        y[i] = int(sample[bn.target])
    return X, y, obs, cards


def normalize_values(
    X: np.ndarray, obs: list[str], cards: dict[str, int]
) -> np.ndarray:
    Xf = X.astype(np.float32)
    for j, v in enumerate(obs):
        denom = max(cards[v] - 1, 1)
        Xf[:, j] = Xf[:, j] / denom
    return Xf


def encode_state(
    observations: dict[str, int],
    obs: list[str],
    cards: dict[str, int],
    budget: int,
) -> np.ndarray:
    values = np.zeros(len(obs), dtype=np.float32)
    mask = np.zeros(len(obs), dtype=np.float32)
    for j, v in enumerate(obs):
        if v in observations:
            values[j] = float(observations[v]) / max(cards[v] - 1, 1)
            mask[j] = 1.0
    step = np.array([len(observations) / max(budget, 1)], dtype=np.float32)
    return np.concatenate([values, mask, step], axis=0)


def random_observed_subset(
    rng: np.random.Generator,
    obs: list[str],
    x: np.ndarray,
    size: int,
) -> dict[str, int]:
    if size <= 0:
        return {}
    idx = rng.choice(len(obs), size=size, replace=False)
    return {obs[j]: int(x[j]) for j in idx}


def oracle_cmi_label(bn, observations: dict[str, int], obs: list[str]) -> int:
    best_j = None
    best_score = -1.0
    for j, v in enumerate(obs):
        if v in observations:
            continue
        score = expected_info_gain_query(bn, observations, v)
        if score > best_score:
            best_j = j
            best_score = score
    if best_j is None:
        raise ValueError("No unobserved feature remains")
    return int(best_j)


def build_gdfs_training_data(
    bn_factory,
    n_states: int,
    budget: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, int]]:
    X_full, _, obs, cards = sample_bn_dataset(bn_factory, n_states, seed)
    rng = np.random.default_rng(seed + 17)
    states = []
    labels = []
    bn = bn_factory()
    for i, x in enumerate(X_full):
        bn.seed(seed + i)
        for _ in range(budget):
            k = int(rng.integers(0, budget))
            observations = random_observed_subset(rng, obs, x, min(k, len(obs) - 1))
            states.append(encode_state(observations, obs, cards, budget))
            labels.append(oracle_cmi_label(bn, observations, obs))
    return (
        np.asarray(states, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        obs,
        cards,
    )


def train_policy_mlp(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    max_iter: int,
    hidden: int,
) -> MLPClassifier:
    clf = MLPClassifier(
        hidden_layer_sizes=(hidden, hidden),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=min(256, max(32, len(X) // 8)),
        learning_rate_init=1e-3,
        max_iter=max_iter,
        early_stopping=True,
        n_iter_no_change=8,
        random_state=seed,
        verbose=False,
    )
    clf.fit(X, y)
    return clf


def xrank_feature_rankings(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, RandomForestClassifier]:
    clf = RandomForestClassifier(
        n_estimators=250,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=seed,
    )
    clf.fit(X, y)
    full_prob = clf.predict_proba(X)
    y_prob = full_prob[np.arange(len(X)), y]
    baselines = np.asarray([np.bincount(X[:, j]).argmax() for j in range(X.shape[1])])
    importances = np.zeros_like(X, dtype=np.float32)
    for j in range(X.shape[1]):
        X_abl = X.copy()
        X_abl[:, j] = baselines[j]
        prob = clf.predict_proba(X_abl)
        importances[:, j] = y_prob - prob[np.arange(len(X)), y]
    rankings = np.argsort(-importances, axis=1)
    return rankings, clf


def build_xrank_training_data(
    bn_factory,
    n_samples: int,
    budget: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, int]]:
    X_full, y, obs, cards = sample_bn_dataset(bn_factory, n_samples, seed)
    rankings, _ = xrank_feature_rankings(X_full, y, seed)
    rng = np.random.default_rng(seed + 29)
    states = []
    labels = []
    for x, ranking in zip(X_full, rankings):
        observed: set[int] = set()
        for k in range(budget):
            if k > 0 and rng.random() < 0.25:
                # Second-stage style imperfect-prefix states.
                observed = set(rng.choice(len(obs), size=k, replace=False).tolist())
            observations = {obs[j]: int(x[j]) for j in observed}
            label = next(int(j) for j in ranking if int(j) not in observed)
            states.append(encode_state(observations, obs, cards, budget))
            labels.append(label)
            observed.add(label)
    return (
        np.asarray(states, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        obs,
        cards,
    )


@dataclass
class LearnedPolicyModel:
    method: str
    clf: MLPClassifier
    obs: list[str]
    cards: dict[str, int]
    budget: int

    def select(self, observations: dict[str, int]) -> str | None:
        candidates = [v for v in self.obs if v not in observations]
        if not candidates:
            return None
        state = encode_state(observations, self.obs, self.cards, self.budget).reshape(
            1, -1
        )
        if hasattr(self.clf, "predict_proba"):
            scores = self.clf.predict_proba(state)[0]
            full_scores = np.full(len(self.obs), -np.inf, dtype=float)
            for cls_idx, cls in enumerate(self.clf.classes_):
                full_scores[int(cls)] = scores[cls_idx]
        else:
            pred = int(self.clf.predict(state)[0])
            full_scores = np.zeros(len(self.obs), dtype=float)
            full_scores[pred] = 1.0
        for j, v in enumerate(self.obs):
            if v in observations:
                full_scores[j] = -np.inf
        return self.obs[int(np.argmax(full_scores))]


class EmpiricalACOModel:
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        obs: list[str],
        cards: dict[str, int],
        budget: int,
        min_count: int = 12,
    ):
        self.X = X
        self.y = y
        self.obs = obs
        self.cards = cards
        self.budget = budget
        self.min_count = min_count
        self._cache: dict[tuple[tuple[tuple[str, int], ...], int], float] = {}
        self._idx_cache: dict[tuple[tuple[str, int], ...], np.ndarray] = {}

    def _key(self, observations: dict[str, int]) -> tuple[tuple[str, int], ...]:
        return tuple(sorted((k, int(v)) for k, v in observations.items()))

    def _indices(self, observations: dict[str, int]) -> np.ndarray:
        key = self._key(observations)
        cached = self._idx_cache.get(key)
        if cached is not None:
            return cached
        if not observations:
            idx = np.arange(len(self.X))
            self._idx_cache[key] = idx
            return idx
        mask = np.ones(len(self.X), dtype=bool)
        for v, val in observations.items():
            j = self.obs.index(v)
            mask &= self.X[:, j] == int(val)
        idx = np.flatnonzero(mask)
        if len(idx) < self.min_count:
            match = np.zeros(len(self.X), dtype=np.int16)
            for v, val in observations.items():
                j = self.obs.index(v)
                match += self.X[:, j] == int(val)
            threshold = int(match.max())
            idx = np.flatnonzero(match == threshold)
            if len(idx) > 800:
                idx = idx[:800]
        self._idx_cache[key] = idx
        return idx

    def _entropy(self, idx: np.ndarray) -> float:
        if len(idx) == 0:
            return math.log(max(len(np.unique(self.y)), 2))
        counts = np.bincount(self.y[idx], minlength=int(self.y.max()) + 1).astype(float)
        p = counts / max(counts.sum(), 1.0)
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())

    def _value(self, observations: dict[str, int], depth: int) -> float:
        key = (self._key(observations), int(depth))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        candidates = [v for v in self.obs if v not in observations]
        if depth <= 0 or not candidates:
            val = -self._entropy(self._indices(observations))
            self._cache[key] = val
            return val
        best = -np.inf
        for q in candidates:
            score = self._expected_after_query(observations, q, depth)
            if score > best:
                best = score
        self._cache[key] = float(best)
        return float(best)

    def _expected_after_query(
        self, observations: dict[str, int], q: str, depth: int
    ) -> float:
        idx = self._indices(observations)
        qj = self.obs.index(q)
        if len(idx) == 0:
            probs = np.full(self.cards[q], 1.0 / self.cards[q])
        else:
            counts = np.bincount(self.X[idx, qj], minlength=self.cards[q]).astype(float)
            probs = counts / max(counts.sum(), 1.0)
        score = 0.0
        for val, p in enumerate(probs):
            if p <= 1e-12:
                continue
            new_obs = dict(observations)
            new_obs[q] = int(val)
            score += float(p) * self._value(new_obs, depth - 1)
        return float(score)

    def select(self, observations: dict[str, int]) -> str | None:
        candidates = [v for v in self.obs if v not in observations]
        if not candidates:
            return None
        depth = max(self.budget - len(observations), 1)
        scores = [
            self._expected_after_query(observations, q, depth) for q in candidates
        ]
        return candidates[int(np.argmax(scores))]


def symmetric_kl(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = np.clip(p, 1e-12, 1.0)
    q = np.clip(q, 1e-12, 1.0)
    p = p / p.sum()
    q = q / q.sum()
    return 0.5 * float(np.sum(p * np.log(p / q)) + np.sum(q * np.log(q / p)))


class SEFAStochasticModel:
    """SEFA-style stochastic encoding adapter.

    SEFA learns a stochastic latent representation for active feature
    acquisition.  In our known-SCM setting we do not train the SEFA latent
    model; instead, we use the SCM itself to sample candidate feature
    realizations and score how much those stochastic completions change the
    target posterior.  This is a setting-matched adapter, not the official
    ICML implementation.
    """

    def __init__(
        self,
        bn_factory,
        budget: int,
        n_imputations: int = 64,
        seed: int = 0,
    ):
        self.method = "sefa_stochastic"
        self.bn = bn_factory()
        self.obs = observable_list(self.bn)
        self.budget = budget
        self.n_imputations = n_imputations
        self.rng = np.random.default_rng(seed)

    def select(self, observations: dict[str, int]) -> str | None:
        candidates = [v for v in self.obs if v not in observations]
        if not candidates:
            return None
        base_post = self.bn.posterior(observations)
        base_entropy = entropy(base_post)
        best_q = None
        best_score = -np.inf
        for q in candidates:
            marg = self.bn.evidence_marginal(q, observations)
            draws = self.rng.choice(len(marg), size=self.n_imputations, p=marg)
            posterior_shift = 0.0
            posterior_entropy = 0.0
            for val in draws:
                new_obs = dict(observations)
                new_obs[q] = int(val)
                post = self.bn.posterior(new_obs)
                posterior_shift += float(np.sum((post - base_post) ** 2))
                posterior_entropy += entropy(post)
            posterior_shift /= max(self.n_imputations, 1)
            posterior_entropy /= max(self.n_imputations, 1)
            score = posterior_shift + (base_entropy - posterior_entropy)
            if score > best_score:
                best_q = q
                best_score = score
        return best_q


class DGAFADistributionModel:
    """DGAFA-style distribution-guided adapter.

    DGAFA uses generative side information and auxiliary rewards to guide AFA.
    Here the true SCM replaces the learned generative model.  The policy scores
    each candidate by target EIG plus a fixed unit-weight conditional
    dependency bonus measuring how much observing the candidate changes the
    distributions of other unobserved variables.
    """

    def __init__(
        self,
        bn_factory,
        budget: int,
        dependency_weight: float = 1.0,
        dependency_top_k: int = 0,
    ):
        self.method = "dgafa_distribution"
        self.bn = bn_factory()
        self.obs = observable_list(self.bn)
        self.budget = budget
        self.dependency_weight = dependency_weight
        self.dependency_top_k = dependency_top_k

    def _dependency_bonus(self, observations: dict[str, int], q: str) -> float:
        others = [v for v in self.obs if v not in observations and v != q]
        if not others:
            return 0.0
        base_marginals = {v: self.bn.evidence_marginal(v, observations) for v in others}
        q_marg = self.bn.evidence_marginal(q, observations)
        expected_shift = 0.0
        for q_val, q_prob in enumerate(q_marg):
            if q_prob <= 1e-12:
                continue
            new_obs = dict(observations)
            new_obs[q] = int(q_val)
            shifts = []
            for r in others:
                after = self.bn.evidence_marginal(r, new_obs)
                shifts.append(symmetric_kl(after, base_marginals[r]))
            shifts.sort(reverse=True)
            if self.dependency_top_k > 0:
                shifts = shifts[: self.dependency_top_k]
            expected_shift += float(q_prob) * float(np.mean(shifts))
        return expected_shift

    def select(self, observations: dict[str, int]) -> str | None:
        candidates = [v for v in self.obs if v not in observations]
        if not candidates:
            return None
        best_q = None
        best_score = -np.inf
        for q in candidates:
            target_eig = expected_info_gain_query(self.bn, observations, q)
            dep_bonus = self._dependency_bonus(observations, q)
            score = target_eig + self.dependency_weight * dep_bonus
            if score > best_score:
                best_q = q
                best_score = score
        return best_q


class LiteraturePolicyAgent(BaseAgent):
    def __init__(self, bn, budget: int, model, seed: int = 0):
        super().__init__(bn, budget, seed)
        self.model = model
        self.name = model.method if hasattr(model, "method") else "literature_policy"

    def select_query(self, observations: dict[str, int], remaining_budget: int):
        return self.model.select(observations)


def evaluation_start(
    base,
    train_index,
    eval_index,
    *,
    train_count,
    train_size,
    eval_count,
    eval_size,
    paper_seeds=False,
):
    """Reserve a disjoint interval of case seeds for every evaluation block."""
    if paper_seeds:
        return base + train_index * 1_000_000 + eval_index * 100_000
    after_training = base + (train_count - 1) * 1_000_000 + train_size
    return after_training + (train_index * eval_count + eval_index) * eval_size


def evaluate_policy_model(
    model, bn_factory, n_trials: int, budget: int, seed_base: int
) -> tuple[float, float]:
    correct = 0
    n_q = 0
    for trial in range(n_trials):
        bn = bn_factory()
        bn.seed(seed_base + trial)
        true = bn.sample()
        agent = LiteraturePolicyAgent(bn, budget, model, seed_base + trial)
        ep = agent.run_episode(true)
        correct += ep["correct"]
        n_q += ep["n_queries"]
    return correct / n_trials, n_q / n_trials


def train_method(
    method: str, bn_factory, budget: int, train_samples: int, train_seed: int, args
):
    if method == "gdfs_learned_cmi":
        X_state, y_state, obs, cards = build_gdfs_training_data(
            bn_factory,
            train_samples,
            budget,
            train_seed,
        )
        clf = train_policy_mlp(
            X_state,
            y_state,
            train_seed,
            args.mlp_max_iter,
            args.hidden,
        )
        return LearnedPolicyModel(method, clf, obs, cards, budget)
    if method == "xrank_style":
        X_state, y_state, obs, cards = build_xrank_training_data(
            bn_factory,
            train_samples,
            budget,
            train_seed,
        )
        clf = train_policy_mlp(
            X_state,
            y_state,
            train_seed,
            args.mlp_max_iter,
            args.hidden,
        )
        return LearnedPolicyModel(method, clf, obs, cards, budget)
    if method == "aco_empirical_oracle":
        X_full, y, obs, cards = sample_bn_dataset(bn_factory, train_samples, train_seed)
        return EmpiricalACOModel(
            X_full, y, obs, cards, budget, min_count=args.aco_min_count
        )
    if method == "sefa_stochastic":
        return SEFAStochasticModel(
            bn_factory,
            budget,
            n_imputations=args.sefa_imputations,
            seed=train_seed,
        )
    if method == "dgafa_distribution":
        return DGAFADistributionModel(
            bn_factory,
            budget,
            dependency_weight=args.dgafa_dependency_weight,
            dependency_top_k=args.dgafa_top_k,
        )
    raise ValueError(f"Unknown method: {method}")


def summarize(raw: pd.DataFrame, saci_results: Path | None) -> pd.DataFrame:
    out = raw.groupby(["benchmark", "method"], as_index=False).agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        accuracy_n=("accuracy", "count"),
        avg_queries_mean=("avg_queries", "mean"),
        train_seconds_mean=("train_seconds", "mean"),
        eval_seconds_mean=("eval_seconds", "mean"),
    )
    out["accuracy_se"] = out["accuracy_std"] / np.sqrt(out["accuracy_n"])
    out["accuracy_ci95"] = [
        t_critical_95(int(n)) * se
        for n, se in zip(out["accuracy_n"], out["accuracy_se"])
    ]
    if saci_results is not None and saci_results.exists():
        df = pd.read_csv(saci_results)
        phi = (
            df[df.method == "saci_phi"]
            .groupby("benchmark", as_index=False)
            .agg(saci_phi_mean=("accuracy", "mean"))
        )
        out = out.merge(phi, on="benchmark", how="left")
        out["saci_phi_minus_baseline"] = out["saci_phi_mean"] - out["accuracy_mean"]
    return out


def write_raw(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benches",
        default="r4_parity,pair_d3,pair_d4,deep_chain_n6,strong_confounded",
    )
    parser.add_argument(
        "--methods",
        default="gdfs_learned_cmi,xrank_style,aco_empirical_oracle",
    )
    parser.add_argument("--train-seeds", type=int, default=3)
    parser.add_argument(
        "--legacy-seeds",
        "--paper-seeds",
        dest="legacy_seeds",
        action="store_true",
        help="Replay the original seed schedule, which overlaps training and evaluation.",
    )
    parser.add_argument("--eval-seeds", type=int, default=3)
    parser.add_argument("--eval-trials", type=int, default=300)
    parser.add_argument("--train-samples", type=int, default=3000)
    parser.add_argument("--mlp-max-iter", type=int, default=120)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--aco-min-count", type=int, default=12)
    parser.add_argument("--sefa-imputations", type=int, default=64)
    parser.add_argument("--dgafa-dependency-weight", type=float, default=1.0)
    parser.add_argument(
        "--dgafa-top-k",
        type=int,
        default=0,
        help="Use the top-k dependency shifts; 0 averages all unobserved variables.",
    )
    parser.add_argument(
        "--saci-results",
        default="results/saci_phi/saci_phi_robust_1000.csv",
    )
    parser.add_argument(
        "--out-raw",
        default="results/saci_phi/saci_phi_literature_baselines_raw.csv",
    )
    parser.add_argument(
        "--out-summary",
        default="results/saci_phi/saci_phi_literature_baselines_summary.csv",
    )
    args = parser.parse_args()
    if args.legacy_seeds:
        print(
            "Legacy replay: evaluation block 0 reuses training case seeds for fitted adapters.",
            file=sys.stderr,
        )

    rows = []
    benches = parse_csv(args.benches)
    methods = parse_csv(args.methods)
    raw_path = _REPO / args.out_raw
    summary_path = _REPO / args.out_summary

    for bench in benches:
        cfg = get_bench_cfg(bench)
        bn_factory = cfg["factory"]
        budget = int(cfg["budget"])
        eval_seed = int(cfg["eval_seed"])
        bn0 = bn_factory()
        print(
            f"\n=== {bench} | budget={budget} | obs={len(bn0.observable)} "
            f"| K={bn0.K} ===",
            flush=True,
        )
        for method in methods:
            for train_seed in range(args.train_seeds):
                t0 = time.time()
                model = train_method(
                    method,
                    bn_factory,
                    budget,
                    args.train_samples,
                    1_000_000 * train_seed + eval_seed,
                    args,
                )
                if not hasattr(model, "method"):
                    model.method = method
                train_seconds = time.time() - t0
                for eval_seed_idx in range(args.eval_seeds):
                    seed_base = evaluation_start(
                        eval_seed,
                        train_seed,
                        eval_seed_idx,
                        train_count=args.train_seeds,
                        train_size=args.train_samples,
                        eval_count=args.eval_seeds,
                        eval_size=args.eval_trials,
                        paper_seeds=args.legacy_seeds,
                    )
                    e0 = time.time()
                    acc, q = evaluate_policy_model(
                        model,
                        bn_factory,
                        args.eval_trials,
                        budget,
                        seed_base,
                    )
                    eval_seconds = time.time() - e0
                    row = dict(
                        benchmark=bench,
                        method=method,
                        train_seed=train_seed,
                        eval_seed_idx=eval_seed_idx,
                        case_seed_start=seed_base,
                        schedule="legacy" if args.legacy_seeds else "disjoint",
                        accuracy=acc,
                        avg_queries=q,
                        train_seconds=train_seconds,
                        eval_seconds=eval_seconds,
                        budget=budget,
                        train_samples=args.train_samples,
                        eval_trials=args.eval_trials,
                    )
                    rows.append(row)
                    write_raw(rows, raw_path)
                    print(
                        f"  {method:22s} train={train_seed} eval={eval_seed_idx} "
                        f"acc={acc:.3f} q={q:.2f} "
                        f"train={train_seconds:.1f}s eval={eval_seconds:.1f}s",
                        flush=True,
                    )

    raw = pd.DataFrame(rows)
    write_raw(rows, raw_path)
    summary = summarize(raw, _REPO / args.saci_results)
    summary.to_csv(summary_path, index=False)
    cols = [
        "benchmark",
        "method",
        "accuracy_mean",
        "accuracy_ci95",
        "saci_phi_mean",
        "saci_phi_minus_baseline",
    ]
    cols = [c for c in cols if c in summary.columns]
    print("\nSummary:")
    print(summary[cols].to_string(index=False))
    print(f"\nSaved raw -> {raw_path}")
    print(f"Saved summary -> {summary_path}")


if __name__ == "__main__":
    main()
