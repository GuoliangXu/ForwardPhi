"""Evaluate adaptive stopping at a common price per query."""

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
    forward_shapley_residual_score,
)
from saci.envs.categorical_bn import make_parity_multiclass_bn  # noqa: E402
from saci.envs.pgmpy_adapter import load_pgmpy_bn  # noqa: E402
from saci.inference.info_gain import expected_info_gain_query  # noqa: E402


BENCHES = {
    "r4": {
        "factory": lambda: make_parity_multiclass_bn(
            n_classes=4,
            n_parity_groups=2,
            parity_size=3,
            n_decoys=4,
            parity_signal=0.95,
            decoy_signal=0.55,
        ),
        "max_budget": 4,
        "candidate_top_k": 0,
    },
    "child": {
        "factory": lambda: load_pgmpy_bn("child"),
        "max_budget": 4,
        "candidate_top_k": 6,
    },
    "insurance": {
        "factory": lambda: load_pgmpy_bn("insurance", target="Accident"),
        "max_budget": 5,
        "candidate_top_k": 6,
    },
}


def parse_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_float_csv(value: str) -> list[float]:
    return [float(part) for part in parse_csv(value)]


def select_query(
    *,
    method: str,
    bn,
    observations: dict[str, int],
    remaining_budget: int,
    cost_threshold: float,
    rng: np.random.Generator,
    n_rollouts: int,
    candidate_top_k: int,
) -> tuple[str | None, float]:
    candidates = [
        variable for variable in sorted(bn.observable) if variable not in observations
    ]
    if not candidates:
        return None, -float("inf")

    one_step = {
        variable: float(expected_info_gain_query(bn, observations, variable))
        for variable in candidates
    }
    if method == "greedy_voi":
        best = max(candidates, key=one_step.get)
        best_score = one_step[best]
    elif method == "forward_phi":
        if candidate_top_k > 0:
            candidates = sorted(
                candidates,
                key=one_step.get,
                reverse=True,
            )[:candidate_top_k]
        scored = []
        for variable in candidates:
            residual = forward_shapley_residual_score(
                bn,
                observations,
                variable,
                remaining_budget,
                rng,
                n_rollouts=n_rollouts,
                exhaustive_sets_max=0,
                future_aggregation="max",
            )
            scored.append((one_step[variable] + residual, variable))
        best_score, best = max(scored)
    else:
        raise KeyError(method)

    if best_score < cost_threshold:
        return None, float(best_score)
    return best, float(best_score)


def run_episode(
    *,
    method: str,
    bn,
    case: dict[str, int],
    max_budget: int,
    cost_threshold: float,
    seed: int,
    n_rollouts: int,
    candidate_top_k: int,
) -> dict:
    rng = np.random.default_rng(seed)
    observations: dict[str, int] = {}
    queries: list[str] = []
    scores: list[float] = []
    stopped_early = False

    for step in range(max_budget):
        action, score = select_query(
            method=method,
            bn=bn,
            observations=observations,
            remaining_budget=max_budget - step,
            cost_threshold=cost_threshold,
            rng=rng,
            n_rollouts=n_rollouts,
            candidate_top_k=candidate_top_k,
        )
        if action is None:
            stopped_early = True
            break
        observations[action] = int(case[action])
        queries.append(action)
        scores.append(score)

    posterior = np.asarray(bn.posterior(observations), dtype=float)
    gold = int(case[bn.target])
    predicted = int(np.argmax(posterior))
    log_score_bits = float(np.log2(max(float(posterior[gold]), 1e-12)))
    query_cost = cost_threshold * len(queries)
    return {
        "correct": int(predicted == gold),
        "n_queries": len(queries),
        "stopped_early": int(stopped_early),
        "log_score_bits": log_score_bits,
        "query_cost_bits": query_cost,
        "net_log_utility_bits": log_score_bits - query_cost,
        "queries": ";".join(queries),
        "acquisition_scores": ";".join(f"{score:.8g}" for score in scores),
    }


def t_ci95(values: pd.Series) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    tcrit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(n, 1.96)
    return float(tcrit * values.std(ddof=1) / math.sqrt(n))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", default="r4,child,insurance")
    parser.add_argument("--methods", default="forward_phi,greedy_voi")
    parser.add_argument(
        "--cost-thresholds",
        default="0,0.002,0.005,0.01,0.02,0.05",
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--eval-trials", type=int, default=300)
    parser.add_argument("--forward-rollouts", type=int, default=4)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO / "results/saci_phi/soft_budget",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    benchmarks = parse_csv(args.benchmarks)
    methods = parse_csv(args.methods)
    thresholds = parse_float_csv(args.cost_thresholds)
    seed_rows = []
    trajectory_rows = []

    for benchmark in benchmarks:
        spec = BENCHES[benchmark]
        for seed in range(args.seeds):
            case_bn = spec["factory"]()
            case_bn.seed(800_000 + seed)
            cases = [case_bn.sample() for _ in range(args.eval_trials)]
            for threshold in thresholds:
                for method in methods:
                    bn = spec["factory"]()
                    started = time.perf_counter()
                    episodes = []
                    for trial, case in enumerate(cases):
                        episode = run_episode(
                            method=method,
                            bn=bn,
                            case=case,
                            max_budget=int(spec["max_budget"]),
                            cost_threshold=threshold,
                            seed=1_000_000 * seed + trial,
                            n_rollouts=args.forward_rollouts,
                            candidate_top_k=int(spec["candidate_top_k"]),
                        )
                        episodes.append(episode)
                        trajectory_rows.append(
                            {
                                "benchmark": benchmark,
                                "method": method,
                                "seed": seed,
                                "trial": trial,
                                "cost_threshold": threshold,
                                "max_budget": int(spec["max_budget"]),
                                **episode,
                            }
                        )
                    elapsed = time.perf_counter() - started
                    seed_rows.append(
                        {
                            "benchmark": benchmark,
                            "method": method,
                            "seed": seed,
                            "cost_threshold": threshold,
                            "max_budget": int(spec["max_budget"]),
                            "accuracy": float(
                                np.mean([row["correct"] for row in episodes])
                            ),
                            "avg_queries": float(
                                np.mean([row["n_queries"] for row in episodes])
                            ),
                            "early_stop_rate": float(
                                np.mean([row["stopped_early"] for row in episodes])
                            ),
                            "log_score_bits": float(
                                np.mean([row["log_score_bits"] for row in episodes])
                            ),
                            "net_log_utility_bits": float(
                                np.mean(
                                    [row["net_log_utility_bits"] for row in episodes]
                                )
                            ),
                            "eval_seconds": elapsed,
                        }
                    )
                    pd.DataFrame(seed_rows).to_csv(
                        args.output_dir / "soft_budget_per_seed.csv",
                        index=False,
                    )
                    print(
                        f"{benchmark:9s} seed={seed} lambda={threshold:.3g} "
                        f"{method:11s} acc={seed_rows[-1]['accuracy']:.3f} "
                        f"q={seed_rows[-1]['avg_queries']:.2f} "
                        f"stop={seed_rows[-1]['early_stop_rate']:.2f} "
                        f"net={seed_rows[-1]['net_log_utility_bits']:.3f} "
                        f"eval={elapsed:.1f}s",
                        flush=True,
                    )

    per_seed = pd.DataFrame(seed_rows)
    group_cols = ["benchmark", "method", "cost_threshold", "max_budget"]
    summary = per_seed.groupby(group_cols, as_index=False).agg(
        accuracy_mean=("accuracy", "mean"),
        avg_queries_mean=("avg_queries", "mean"),
        early_stop_rate_mean=("early_stop_rate", "mean"),
        log_score_bits_mean=("log_score_bits", "mean"),
        net_log_utility_bits_mean=("net_log_utility_bits", "mean"),
        eval_seconds_mean=("eval_seconds", "mean"),
        n_seeds=("seed", "count"),
    )
    for metric in ["accuracy", "avg_queries", "net_log_utility_bits"]:
        ci = (
            per_seed.groupby(group_cols)[metric]
            .apply(t_ci95)
            .rename(f"{metric}_ci95")
            .reset_index()
        )
        summary = summary.merge(ci, on=group_cols, how="left")

    comparison_rows = []
    for (benchmark, threshold), group in per_seed.groupby(
        ["benchmark", "cost_threshold"]
    ):
        forward = group[group["method"] == "forward_phi"].set_index("seed")
        greedy = group[group["method"] == "greedy_voi"].set_index("seed")
        common = forward.index.intersection(greedy.index)
        row = {
            "benchmark": benchmark,
            "cost_threshold": threshold,
            "n_seeds": len(common),
        }
        for metric in ["accuracy", "avg_queries", "net_log_utility_bits"]:
            delta = forward.loc[common, metric] - greedy.loc[common, metric]
            row[f"paired_delta_{metric}_mean"] = float(delta.mean())
            row[f"paired_delta_{metric}_ci95"] = t_ci95(delta)
        comparison_rows.append(row)

    per_seed.to_csv(
        args.output_dir / "soft_budget_per_seed.csv",
        index=False,
    )
    summary.to_csv(
        args.output_dir / "soft_budget_summary.csv",
        index=False,
    )
    pd.DataFrame(comparison_rows).to_csv(
        args.output_dir / "soft_budget_comparison.csv",
        index=False,
    )
    pd.DataFrame(trajectory_rows).to_csv(
        args.output_dir / "soft_budget_trajectories.csv",
        index=False,
    )
    print("\n" + summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
