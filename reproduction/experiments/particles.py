"""Compare exact inference with likelihood weighting on learned networks."""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from experiments.tabular import learn_tan_bn  # noqa: E402
from experiments.learned_bn import (  # noqa: E402
    BENCHES,
    evaluate,
    sample_split,
)


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def t_ci95(values: pd.Series) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    tcrit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(n, 1.96)
    return float(tcrit * values.std(ddof=1) / math.sqrt(n))


class LikelihoodWeightedBN:
    """CategoricalBN-compatible likelihood-weighting inference wrapper."""

    def __init__(self, bn, *, n_particles: int, seed: int):
        if n_particles <= 0:
            raise ValueError("n_particles must be positive")
        self.bn = bn
        self.n_particles = int(n_particles)
        self.base_seed = int(seed)
        self.nodes = bn.nodes
        self.parents = bn.parents
        self.cardinalities = bn.cardinalities
        self.cpds = bn.cpds
        self.target = bn.target
        self.observable = bn.observable
        self._cache: dict[tuple[str, frozenset], np.ndarray] = {}

    @property
    def K(self) -> int:
        return int(self.cardinalities[self.target])

    def _state_seed(self, query: str, observations: dict[str, int]) -> int:
        state = "|".join(
            [str(self.base_seed), query]
            + [f"{key}={value}" for key, value in sorted(observations.items())]
        )
        digest = hashlib.blake2b(state.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % (2**32)

    def _infer(self, query: str, observations: dict[str, int]) -> np.ndarray:
        if query in observations:
            result = np.zeros(self.cardinalities[query], dtype=float)
            result[int(observations[query])] = 1.0
            return result

        key = (query, frozenset(observations.items()))
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        rng = np.random.default_rng(self._state_seed(query, observations))
        n = self.n_particles
        weights = np.ones(n, dtype=float)
        values: dict[str, np.ndarray] = {}
        rows = np.arange(n)

        for node in self.nodes:
            parents = self.parents.get(node, [])
            parent_values = tuple(values[parent] for parent in parents)
            probabilities = np.asarray(self.cpds[node][parent_values], dtype=float)
            if not parents:
                probabilities = np.broadcast_to(probabilities, (n, probabilities.size))

            if node in observations:
                observed = int(observations[node])
                values[node] = np.full(n, observed, dtype=int)
                weights *= probabilities[rows, observed]
                max_weight = float(weights.max())
                if max_weight > 0.0:
                    weights /= max_weight
            else:
                draws = rng.random(n)
                cumulative = np.cumsum(probabilities, axis=1)
                sampled = (draws[:, None] > cumulative).sum(axis=1)
                values[node] = np.minimum(
                    sampled,
                    self.cardinalities[node] - 1,
                ).astype(int)

        histogram = np.bincount(
            values[query],
            weights=weights,
            minlength=self.cardinalities[query],
        ).astype(float)
        total = float(histogram.sum())
        if total <= 0.0:
            histogram.fill(1.0 / len(histogram))
        else:
            histogram /= total
        self._cache[key] = histogram
        return histogram

    def posterior(self, observations: dict[str, int]) -> np.ndarray:
        return self._infer(self.target, observations)

    def evidence_marginal(
        self,
        query: str,
        observations: dict[str, int],
    ) -> np.ndarray:
        return self._infer(query, observations)


def posterior_diagnostics(
    *,
    exact_bn,
    approximate_bn,
    split,
    budget: int,
    n_states: int,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    total_variation: list[float] = []
    map_agreement: list[int] = []
    for _ in range(n_states):
        idx = int(rng.integers(len(split.X_test)))
        row = split.X_test.iloc[idx]
        depth = int(rng.integers(budget + 1))
        features = rng.choice(
            list(split.X_test.columns),
            size=depth,
            replace=False,
        )
        observations = {feature: int(row[feature]) for feature in features}
        exact = np.asarray(exact_bn.posterior(observations), dtype=float)
        approximate = np.asarray(
            approximate_bn.posterior(observations),
            dtype=float,
        )
        total_variation.append(0.5 * float(np.abs(exact - approximate).sum()))
        map_agreement.append(int(exact.argmax() == approximate.argmax()))
    return float(np.mean(total_variation)), float(np.mean(map_agreement))


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in raw.groupby(
        ["benchmark", "inference", "n_particles", "budget"],
        sort=False,
    ):
        rows.append(
            {
                "benchmark": keys[0],
                "inference": keys[1],
                "n_particles": keys[2],
                "budget": keys[3],
                "accuracy_mean": group["accuracy"].mean(),
                "accuracy_ci95": t_ci95(group["accuracy"]),
                "posterior_tv_mean": group["posterior_tv"].mean(),
                "posterior_tv_ci95": t_ci95(group["posterior_tv"]),
                "map_agreement_mean": group["map_agreement"].mean(),
                "eval_seconds_mean": group["eval_seconds"].mean(),
                "n_seeds": len(group),
            }
        )
    summary = pd.DataFrame(rows)
    exact = (
        summary[summary["inference"] == "exact"]
        .set_index(["benchmark", "budget"])["accuracy_mean"]
        .rename("exact_accuracy")
    )
    summary = summary.join(exact, on=["benchmark", "budget"])
    summary["delta_from_exact"] = summary["accuracy_mean"] - summary["exact_accuracy"]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", default="child,insurance")
    parser.add_argument("--particles", default="512")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=500)
    parser.add_argument("--eval-trials", type=int, default=300)
    parser.add_argument("--posterior-states", type=int, default=200)
    parser.add_argument("--forward-rollouts", type=int, default=4)
    parser.add_argument("--forward-candidate-top-k", type=int, default=6)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO / "results/saci_phi/approximate_posterior",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "approximate_posterior_raw.csv"
    summary_path = args.output_dir / "approximate_posterior_summary.csv"
    particle_counts = [int(value) for value in parse_csv(args.particles)]
    rows: list[dict] = []

    for benchmark in parse_csv(args.benchmarks):
        spec = BENCHES[benchmark]
        budget = int(spec["budget"])
        for seed in range(args.seeds):
            _, split = sample_split(
                spec["factory"],
                n_train=args.n_train,
                n_test=args.n_test,
                seed=100_000 * seed + 17,
            )
            exact_bn = learn_tan_bn(split)
            models = [("exact", 0, exact_bn)]
            models.extend(
                (
                    "likelihood_weighting",
                    n_particles,
                    LikelihoodWeightedBN(
                        exact_bn,
                        n_particles=n_particles,
                        seed=10_000 * seed + n_particles,
                    ),
                )
                for n_particles in particle_counts
            )

            for inference, n_particles, model in models:
                if inference == "exact":
                    posterior_tv = 0.0
                    map_agreement = 1.0
                else:
                    posterior_tv, map_agreement = posterior_diagnostics(
                        exact_bn=exact_bn,
                        approximate_bn=model,
                        split=split,
                        budget=budget,
                        n_states=args.posterior_states,
                        seed=900_000 + seed,
                    )
                started = time.perf_counter()
                accuracy, avg_queries = evaluate(
                    method="forward_phi",
                    bn=model,
                    split=split,
                    budget=budget,
                    n_trials=args.eval_trials,
                    seed=1_000_000 + seed * 10_000,
                    args=args,
                )
                elapsed = time.perf_counter() - started
                row = {
                    "benchmark": benchmark,
                    "seed": seed,
                    "model_source": "learned_tan",
                    "inference": inference,
                    "n_particles": n_particles,
                    "budget": budget,
                    "accuracy": accuracy,
                    "avg_queries": avg_queries,
                    "posterior_tv": posterior_tv,
                    "map_agreement": map_agreement,
                    "eval_seconds": elapsed,
                    "eval_trials": args.eval_trials,
                    "posterior_states": args.posterior_states,
                    "n_train": args.n_train,
                    "n_test": args.n_test,
                }
                rows.append(row)
                pd.DataFrame(rows).to_csv(raw_path, index=False)
                print(
                    f"{benchmark} seed={seed} {inference} n={n_particles} "
                    f"acc={accuracy:.3f} TV={posterior_tv:.4f} "
                    f"MAP={map_agreement:.3f} time={elapsed:.1f}s",
                    flush=True,
                )

    summary = summarize(pd.DataFrame(rows))
    summary.to_csv(summary_path, index=False)
    print("\n" + summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
