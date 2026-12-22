"""Fit TAN models to samples from public Bayesian networks."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from experiments.tabular import (  # noqa: E402
    EncodedSplit,
    StaticIGAgent,
    learn_tan_bn,
)
from saci.agents import GreedyVOIAgent, RandomAgent  # noqa: E402
from saci.agents.forward_shapley import ForwardShapleyVOIAgent  # noqa: E402
from saci.envs.pgmpy_adapter import load_pgmpy_bn  # noqa: E402


BENCHES = {
    "child": {
        "factory": lambda: load_pgmpy_bn("child"),
        "budget": 3,
    },
    "insurance": {
        "factory": lambda: load_pgmpy_bn("insurance", target="Accident"),
        "budget": 4,
    },
    "win95pts": {
        "factory": lambda: load_pgmpy_bn("win95pts"),
        "budget": 4,
    },
}


def parse_csv(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def t_critical_95(n: int) -> float:
    return {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(n, 1.96)


def sample_split(factory, n_train: int, n_test: int, seed: int):
    bn = factory()
    observables = sorted(bn.observable)
    bn.seed(seed)
    train_rows = [bn.sample() for _ in range(n_train)]
    bn.seed(seed + 1_000_000)
    test_rows = [bn.sample() for _ in range(n_test)]
    cards = {name: int(bn.cardinalities[name]) for name in observables}

    def frame(rows):
        X = pd.DataFrame(
            [{name: int(row[name]) for name in observables} for row in rows]
        )
        y = pd.Series(
            [int(row[bn.target]) for row in rows],
            name="target",
            dtype=int,
        )
        return X, y

    X_train, y_train = frame(train_rows)
    X_test, y_test = frame(test_rows)
    split = EncodedSplit(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        feature_cards=cards,
        target_card=int(bn.cardinalities[bn.target]),
    )
    return bn, split


def make_agent(method: str, bn, budget: int, seed: int, args):
    if method == "forward_phi":
        return ForwardShapleyVOIAgent(
            bn,
            budget,
            seed=seed,
            n_rollouts=args.forward_rollouts,
            exhaustive_sets_max=0,
            candidate_top_k=args.forward_candidate_top_k,
            future_aggregation="max",
        )
    if method == "greedy_voi":
        return GreedyVOIAgent(bn, budget, seed=seed)
    if method == "static_ig":
        return StaticIGAgent(bn, budget, seed=seed)
    if method == "random":
        return RandomAgent(bn, budget, seed=seed)
    raise KeyError(method)


def evaluate(
    *,
    method: str,
    bn,
    split: EncodedSplit,
    budget: int,
    n_trials: int,
    seed: int,
    args,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    picks = rng.choice(
        len(split.X_test),
        size=n_trials,
        replace=n_trials > len(split.X_test),
    )
    correct = 0
    queries = 0
    for trial, idx in enumerate(picks):
        row = split.X_test.iloc[int(idx)]
        case = {name: int(row[name]) for name in split.X_test.columns}
        case[bn.target] = int(split.y_test.iloc[int(idx)])
        agent = make_agent(method, bn, budget, seed + trial, args)
        episode = agent.run_episode(case)
        correct += int(episode["correct"])
        queries += int(episode["n_queries"])
    return correct / n_trials, queries / n_trials


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    summary = raw.groupby(
        ["benchmark", "model_source", "method", "budget"],
        as_index=False,
    ).agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        accuracy_n=("accuracy", "count"),
        avg_queries_mean=("avg_queries", "mean"),
        eval_seconds_mean=("eval_seconds", "mean"),
        fit_seconds_mean=("fit_seconds", "mean"),
        n_features=("n_features", "first"),
        n_train=("n_train", "first"),
        n_test=("n_test", "first"),
    )
    summary["accuracy_ci95"] = [
        t_critical_95(int(n)) * float(std) / math.sqrt(int(n)) if int(n) > 1 else 0.0
        for std, n in zip(summary["accuracy_std"], summary["accuracy_n"])
    ]
    learned = summary[summary["model_source"] == "learned_tan"].pivot_table(
        index=["benchmark", "budget"],
        columns="method",
        values="accuracy_mean",
        aggfunc="first",
    )
    for baseline in ["greedy_voi", "static_ig", "random"]:
        if "forward_phi" in learned.columns and baseline in learned.columns:
            delta = (learned["forward_phi"] - learned[baseline]).rename(
                f"delta_{baseline}"
            )
            delta = delta.reset_index()
            delta["model_source"] = "learned_tan"
            summary = summary.merge(
                delta,
                on=["benchmark", "model_source", "budget"],
                how="left",
            )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", default="child,insurance,win95pts")
    parser.add_argument(
        "--methods",
        default="forward_phi,greedy_voi,static_ig,random",
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=500)
    parser.add_argument("--eval-trials", type=int, default=300)
    parser.add_argument("--forward-rollouts", type=int, default=4)
    parser.add_argument("--forward-candidate-top-k", type=int, default=6)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO / "results/saci_phi/public_bn_learned",
    )
    args = parser.parse_args()

    benches = parse_csv(args.benchmarks)
    methods = parse_csv(args.methods)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "public_bn_learned_raw.csv"
    rows: list[dict] = []

    for benchmark in benches:
        if benchmark not in BENCHES:
            raise KeyError(f"Unknown benchmark {benchmark}")
        spec = BENCHES[benchmark]
        for seed in range(args.seeds):
            true_bn, split = sample_split(
                spec["factory"],
                n_train=args.n_train,
                n_test=args.n_test,
                seed=100_000 * seed + 17,
            )
            fit_start = time.perf_counter()
            learned_bn = learn_tan_bn(split)
            fit_seconds = time.perf_counter() - fit_start
            print(
                f"=== {benchmark} seed={seed} features={len(true_bn.observable)} "
                f"fit={fit_seconds:.2f}s ===",
                flush=True,
            )
            for model_source, bn in [
                ("oracle_bn", true_bn),
                ("learned_tan", learned_bn),
            ]:
                for method in methods:
                    started = time.perf_counter()
                    accuracy, avg_queries = evaluate(
                        method=method,
                        bn=bn,
                        split=split,
                        budget=int(spec["budget"]),
                        n_trials=args.eval_trials,
                        seed=1_000_000 + seed * 10_000,
                        args=args,
                    )
                    elapsed = time.perf_counter() - started
                    row = {
                        "benchmark": benchmark,
                        "model_source": model_source,
                        "method": method,
                        "seed": seed,
                        "budget": int(spec["budget"]),
                        "accuracy": accuracy,
                        "avg_queries": avg_queries,
                        "fit_seconds": (
                            fit_seconds if model_source == "learned_tan" else 0.0
                        ),
                        "eval_seconds": elapsed,
                        "n_features": len(true_bn.observable),
                        "n_train": args.n_train,
                        "n_test": args.n_test,
                        "forward_rollouts": (
                            args.forward_rollouts if method == "forward_phi" else 0
                        ),
                        "candidate_top_k": (
                            args.forward_candidate_top_k
                            if method == "forward_phi"
                            else 0
                        ),
                    }
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(raw_path, index=False)
                    print(
                        f"  {model_source:11s} {method:12s} "
                        f"acc={accuracy:.3f} eval={elapsed:.2f}s",
                        flush=True,
                    )

    raw = pd.DataFrame(rows)
    summary = summarize(raw)
    summary.to_csv(
        args.output_dir / "public_bn_learned_summary.csv",
        index=False,
    )
    report_cols = [
        "benchmark",
        "model_source",
        "method",
        "budget",
        "accuracy_mean",
        "accuracy_ci95",
        "delta_greedy_voi",
        "delta_static_ig",
        "delta_random",
        "fit_seconds_mean",
        "eval_seconds_mean",
        "n_features",
    ]
    report_cols = [column for column in report_cols if column in summary]
    print("\n" + summary[report_cols].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
