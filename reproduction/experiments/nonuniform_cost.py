"""Evaluate acquisition with a separate cost for each feature."""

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

from saci.agents.forward_shapley import (  # noqa: E402
    _action_residual_for_completion,
    _sample_value,
)
from saci.envs.pgmpy_adapter import load_pgmpy_bn  # noqa: E402
from saci.inference.info_gain import expected_info_gain_query  # noqa: E402


BENCHES = {
    "child": {
        "factory": lambda: load_pgmpy_bn("child"),
        "cost_budget": 4.0,
    },
    "insurance": {
        "factory": lambda: load_pgmpy_bn("insurance", target="Accident"),
        "cost_budget": 5.0,
    },
}


def parse_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def feature_costs(bn) -> dict[str, float]:
    """Map observed cardinality to reproducible costs in {1.0, 1.5, 2.0}."""
    costs = {}
    for variable in sorted(bn.observable):
        bits = math.ceil(math.log2(max(int(bn.cardinalities[variable]), 2)))
        costs[variable] = min(0.5 + 0.5 * bits, 2.0)
    return costs


def _cost_feasible_forward_residual(
    *,
    bn,
    observations: dict[str, int],
    action: str,
    remaining_cost: float,
    costs: dict[str, float],
    rng: np.random.Generator,
    n_rollouts: int,
) -> float:
    after_action = remaining_cost - costs[action]
    if after_action < -1e-9:
        return -float("inf")

    value_probs = np.asarray(
        bn.evidence_marginal(action, observations),
        dtype=float,
    )
    value_probs = value_probs / max(float(value_probs.sum()), 1e-12)
    candidates = [
        variable
        for variable in sorted(bn.observable)
        if variable not in observations
        and variable != action
        and costs[variable] <= after_action + 1e-9
    ]
    scores = []
    for _ in range(max(int(n_rollouts), 1)):
        value = int(rng.choice(len(value_probs), p=value_probs))
        future = []
        future_cost = 0.0
        for variable in rng.permutation(candidates).tolist():
            candidate_cost = costs[variable]
            if future_cost + candidate_cost <= after_action + 1e-9:
                future.append(variable)
                future_cost += candidate_cost

        completion = [(action, value)]
        running = {**observations, action: value}
        for variable in future:
            future_value = _sample_value(bn, variable, running, rng)
            completion.append((variable, future_value))
            running[variable] = future_value
        scores.append(
            _action_residual_for_completion(
                bn,
                observations,
                completion,
            )
        )
    return float(max(scores, default=0.0))


def choose_action(
    *,
    method: str,
    bn,
    observations: dict[str, int],
    remaining_cost: float,
    costs: dict[str, float],
    rng: np.random.Generator,
    n_rollouts: int,
    candidate_top_k: int,
    static_order: list[str],
) -> str | None:
    feasible = [
        variable
        for variable in sorted(bn.observable)
        if variable not in observations and costs[variable] <= remaining_cost + 1e-9
    ]
    if not feasible:
        return None
    if method == "random_feasible":
        return str(rng.choice(feasible))
    if method == "static_ig_per_cost":
        return next(variable for variable in static_order if variable in feasible)

    one_step = {
        variable: float(expected_info_gain_query(bn, observations, variable))
        for variable in feasible
    }
    if method == "greedy_voi_per_cost":
        return max(
            feasible,
            key=lambda variable: one_step[variable] / costs[variable],
        )
    if method != "forward_phi_cost":
        raise KeyError(method)

    candidates = sorted(
        feasible,
        key=lambda variable: one_step[variable] / costs[variable],
        reverse=True,
    )
    if candidate_top_k > 0:
        candidates = candidates[:candidate_top_k]
    scored = []
    for variable in candidates:
        residual = _cost_feasible_forward_residual(
            bn=bn,
            observations=observations,
            action=variable,
            remaining_cost=remaining_cost,
            costs=costs,
            rng=rng,
            n_rollouts=n_rollouts,
        )
        scored.append(
            (
                (one_step[variable] + residual) / costs[variable],
                variable,
            )
        )
    return max(scored)[1]


def run_episode(
    *,
    method: str,
    bn,
    case: dict[str, int],
    cost_budget: float,
    costs: dict[str, float],
    seed: int,
    n_rollouts: int,
    candidate_top_k: int,
) -> dict:
    rng = np.random.default_rng(seed)
    observations: dict[str, int] = {}
    queries = []
    spent = 0.0
    static_order = sorted(
        bn.observable,
        key=lambda variable: float(expected_info_gain_query(bn, {}, variable))
        / costs[variable],
        reverse=True,
    )
    while True:
        remaining = cost_budget - spent
        action = choose_action(
            method=method,
            bn=bn,
            observations=observations,
            remaining_cost=remaining,
            costs=costs,
            rng=rng,
            n_rollouts=n_rollouts,
            candidate_top_k=candidate_top_k,
            static_order=static_order,
        )
        if action is None:
            break
        observations[action] = int(case[action])
        queries.append(action)
        spent += costs[action]
        if spent > cost_budget + 1e-9:
            raise AssertionError("Acquisition trajectory exceeded its cost budget.")

    predicted = int(np.argmax(bn.posterior(observations)))
    return {
        "correct": int(predicted == int(case[bn.target])),
        "n_queries": len(queries),
        "spent_cost": spent,
        "queries": ";".join(queries),
    }


def t_ci95(values: pd.Series) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    tcrit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(n, 1.96)
    return float(tcrit * values.std(ddof=1) / math.sqrt(n))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", default="child,insurance")
    parser.add_argument(
        "--methods",
        default=(
            "forward_phi_cost,greedy_voi_per_cost,static_ig_per_cost,random_feasible"
        ),
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--eval-trials", type=int, default=300)
    parser.add_argument("--forward-rollouts", type=int, default=4)
    parser.add_argument("--forward-candidate-top-k", type=int, default=6)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO / "results/saci_phi/nonuniform_cost",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    benchmarks = parse_csv(args.benchmarks)
    methods = parse_csv(args.methods)
    rows = []
    trajectory_rows = []

    for benchmark in benchmarks:
        spec = BENCHES[benchmark]
        for seed in range(args.seeds):
            bn = spec["factory"]()
            bn.seed(500_000 + seed)
            cases = [bn.sample() for _ in range(args.eval_trials)]
            costs = feature_costs(bn)
            for method in methods:
                started = time.perf_counter()
                episodes = []
                for trial, case in enumerate(cases):
                    episode = run_episode(
                        method=method,
                        bn=bn,
                        case=case,
                        cost_budget=float(spec["cost_budget"]),
                        costs=costs,
                        seed=1_000_000 * seed + trial,
                        n_rollouts=args.forward_rollouts,
                        candidate_top_k=args.forward_candidate_top_k,
                    )
                    episodes.append(episode)
                    trajectory_rows.append(
                        {
                            "benchmark": benchmark,
                            "method": method,
                            "seed": seed,
                            "trial": trial,
                            **episode,
                        }
                    )
                elapsed = time.perf_counter() - started
                accuracy = float(np.mean([row["correct"] for row in episodes]))
                avg_cost = float(np.mean([row["spent_cost"] for row in episodes]))
                avg_queries = float(np.mean([row["n_queries"] for row in episodes]))
                rows.append(
                    {
                        "benchmark": benchmark,
                        "method": method,
                        "seed": seed,
                        "cost_budget": float(spec["cost_budget"]),
                        "accuracy": accuracy,
                        "avg_cost": avg_cost,
                        "avg_queries": avg_queries,
                        "eval_seconds": elapsed,
                        "n_features": len(bn.observable),
                        "min_feature_cost": min(costs.values()),
                        "max_feature_cost": max(costs.values()),
                    }
                )
                pd.DataFrame(rows).to_csv(
                    args.output_dir / "nonuniform_cost_raw.csv",
                    index=False,
                )
                print(
                    f"{benchmark:9s} seed={seed} {method:22s} "
                    f"acc={accuracy:.3f} cost={avg_cost:.2f} "
                    f"queries={avg_queries:.2f} eval={elapsed:.2f}s",
                    flush=True,
                )

    raw = pd.DataFrame(rows)
    summary = raw.groupby(
        ["benchmark", "method", "cost_budget"],
        as_index=False,
    ).agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        accuracy_n=("accuracy", "count"),
        avg_cost_mean=("avg_cost", "mean"),
        avg_queries_mean=("avg_queries", "mean"),
        eval_seconds_mean=("eval_seconds", "mean"),
        n_features=("n_features", "first"),
        min_feature_cost=("min_feature_cost", "first"),
        max_feature_cost=("max_feature_cost", "first"),
    )
    summary["accuracy_ci95"] = (
        raw.groupby(["benchmark", "method", "cost_budget"])["accuracy"]
        .apply(t_ci95)
        .to_numpy()
    )
    forward = summary[summary["method"] == "forward_phi_cost"].set_index(
        ["benchmark", "cost_budget"]
    )["accuracy_mean"]
    for baseline in [
        "greedy_voi_per_cost",
        "static_ig_per_cost",
        "random_feasible",
    ]:
        baseline_scores = summary[summary["method"] == baseline].set_index(
            ["benchmark", "cost_budget"]
        )["accuracy_mean"]
        delta = (forward - baseline_scores).rename(f"delta_{baseline}")
        summary = summary.merge(
            delta.reset_index(),
            on=["benchmark", "cost_budget"],
            how="left",
        )
    summary.to_csv(
        args.output_dir / "nonuniform_cost_summary.csv",
        index=False,
    )
    pd.DataFrame(trajectory_rows).to_csv(
        args.output_dir / "nonuniform_cost_trajectories.csv",
        index=False,
    )
    print("\n" + summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
