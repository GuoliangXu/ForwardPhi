"""Evaluate policies at fixed training checkpoints."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO))

from experiments.benchmarks import BENCHES  # noqa: E402
from saci.algorithms.shapley_grpo import (  # noqa: E402
    evidence_utility,
    sampled_shapley_evidence_credits,
    shapley_evidence_credits,
)
from saci.envs.pgmpy_adapter import load_pgmpy_bn  # noqa: E402


EXTRA_BENCHES = {
    "alarm": lambda: load_pgmpy_bn("alarm"),
    "hepar2": lambda: load_pgmpy_bn("hepar2"),
    "pathfinder": lambda: load_pgmpy_bn("pathfinder"),
    "win95pts": lambda: load_pgmpy_bn("win95pts"),
    "diabetes": lambda: load_pgmpy_bn("diabetes"),
    "hailfinder": lambda: load_pgmpy_bn("hailfinder"),
}


def parse_csv(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def parse_int_csv(value: str) -> list[int]:
    return [int(x) for x in parse_csv(value)]


def bench_factory(name: str):
    if name in BENCHES:
        return BENCHES[name]["factory"]
    if name in EXTRA_BENCHES:
        return EXTRA_BENCHES[name]
    raise KeyError(f"Unknown benchmark: {name}")


def choose_evidence(
    bn,
    true_state: dict[str, int],
    budget: int,
    rng: np.random.Generator,
) -> list[tuple[str, int]]:
    observable = sorted(bn.observable)
    if budget > len(observable):
        raise ValueError(f"budget={budget} > n_observable={len(observable)}")
    chosen = rng.choice(observable, size=budget, replace=False)
    return [(str(v), int(true_state[str(v)])) for v in chosen]


def clear_inference_cache(bn) -> None:
    """Clear posterior caches between estimator timings.

    We keep the pgmpy VE backend itself because constructing the inference
    object is setup cost, but we remove posterior/marginal memoization so
    exact and sampled estimates are timed on comparable cache state.
    """
    if hasattr(bn, "_posterior_cache"):
        bn._posterior_cache.clear()
    if hasattr(bn, "_marginal_cache"):
        bn._marginal_cache.clear()


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return float("nan")
    ra = pd.Series(a).rank(method="average").to_numpy()
    rb = pd.Series(b).rank(method="average").to_numpy()
    if np.std(ra) <= 1e-12 or np.std(rb) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def run_one(
    bench: str,
    budget: int,
    n_samples: int,
    permutations: list[int],
    exact_max_budget: int,
    seed: int,
) -> pd.DataFrame:
    factory = bench_factory(bench)
    bn = factory()
    rng = np.random.default_rng(seed)
    rows = []
    print(
        f"\n=== sampled scaling: {bench} | nodes={len(bn.nodes)} "
        f"obs={len(bn.observable)} K={bn.K} budget={budget} ===",
        flush=True,
    )

    for sample_idx in range(n_samples):
        bn.seed(seed * 100_000 + sample_idx)
        true = bn.sample()
        evidence = choose_evidence(bn, true, budget, rng)
        total_utility = evidence_utility(bn, tuple(evidence))

        exact = None
        exact_seconds = float("nan")
        if budget <= exact_max_budget:
            clear_inference_cache(bn)
            t0 = time.perf_counter()
            exact = shapley_evidence_credits(bn, evidence)
            exact_seconds = time.perf_counter() - t0
            rows.append(
                dict(
                    benchmark=bench,
                    n_nodes=len(bn.nodes),
                    n_observable=len(bn.observable),
                    target=bn.target,
                    target_cardinality=bn.K,
                    budget=budget,
                    sample_idx=sample_idx,
                    estimator="exact",
                    permutations=0,
                    seconds=exact_seconds,
                    ms_per_credit=1000.0 * exact_seconds / max(budget, 1),
                    total_utility=total_utility,
                    efficiency_error=abs(float(np.sum(exact)) - total_utility),
                    l1_error=np.nan,
                    l2_error=np.nan,
                    max_abs_error=np.nan,
                    rank_corr=np.nan,
                    theoretical_posterior_calls=2**budget,
                )
            )

        for n_perm in permutations:
            clear_inference_cache(bn)
            t0 = time.perf_counter()
            approx = sampled_shapley_evidence_credits(
                bn,
                evidence,
                n_permutations=n_perm,
                seed=seed * 1_000_000 + sample_idx * 10_000 + n_perm,
            )
            seconds = time.perf_counter() - t0
            if exact is None:
                l1 = l2 = max_abs = corr = np.nan
            else:
                diff = approx - exact
                l1 = float(np.mean(np.abs(diff)))
                l2 = float(np.sqrt(np.mean(diff * diff)))
                max_abs = float(np.max(np.abs(diff)))
                corr = rank_corr(exact, approx)
            rows.append(
                dict(
                    benchmark=bench,
                    n_nodes=len(bn.nodes),
                    n_observable=len(bn.observable),
                    target=bn.target,
                    target_cardinality=bn.K,
                    budget=budget,
                    sample_idx=sample_idx,
                    estimator="sampled",
                    permutations=n_perm,
                    seconds=seconds,
                    ms_per_credit=1000.0 * seconds / max(budget, 1),
                    total_utility=total_utility,
                    efficiency_error=abs(float(np.sum(approx)) - total_utility),
                    l1_error=l1,
                    l2_error=l2,
                    max_abs_error=max_abs,
                    rank_corr=corr,
                    theoretical_posterior_calls=n_perm * budget,
                )
            )

    df = pd.DataFrame(rows)
    compact = (
        df.groupby(["estimator", "permutations"], dropna=False)
        .agg(
            seconds_mean=("seconds", "mean"),
            ms_per_credit_mean=("ms_per_credit", "mean"),
            efficiency_error_max=("efficiency_error", "max"),
            l1_error_mean=("l1_error", "mean"),
            rank_corr_mean=("rank_corr", "mean"),
        )
        .reset_index()
    )
    print(compact.to_string(index=False), flush=True)
    return df


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    return raw.groupby(
        [
            "benchmark",
            "n_nodes",
            "n_observable",
            "target",
            "budget",
            "estimator",
            "permutations",
        ],
        as_index=False,
    ).agg(
        samples=("sample_idx", "count"),
        seconds_mean=("seconds", "mean"),
        seconds_std=("seconds", "std"),
        ms_per_credit_mean=("ms_per_credit", "mean"),
        total_utility_mean=("total_utility", "mean"),
        efficiency_error_max=("efficiency_error", "max"),
        l1_error_mean=("l1_error", "mean"),
        l2_error_mean=("l2_error", "mean"),
        max_abs_error_mean=("max_abs_error", "mean"),
        rank_corr_mean=("rank_corr", "mean"),
        theoretical_posterior_calls=("theoretical_posterior_calls", "first"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benches",
        default="r4_parity,insurance,win95pts,diabetes",
    )
    parser.add_argument("--budgets", default="4,8,12,16")
    parser.add_argument("--permutations", default="16,32,64")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--exact-max-budget", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", default="results/saci_phi")
    args = parser.parse_args()

    benches = parse_csv(args.benches)
    budgets = parse_int_csv(args.budgets)
    permutations = parse_int_csv(args.permutations)
    out_dir = _REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for bench in benches:
        factory = bench_factory(bench)
        bn = factory()
        for budget in budgets:
            if budget > len(bn.observable):
                print(
                    f"skip {bench} budget={budget}: only {len(bn.observable)} observables",
                    flush=True,
                )
                continue
            frames.append(
                run_one(
                    bench,
                    budget,
                    args.samples,
                    permutations,
                    args.exact_max_budget,
                    args.seed,
                )
            )

    raw = pd.concat(frames, ignore_index=True)
    raw_path = out_dir / "saci_phi_sampled_shapley_scaling_raw.csv"
    raw.to_csv(raw_path, index=False)

    summary = summarize(raw)
    summary_path = out_dir / "saci_phi_sampled_shapley_scaling_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\nSaved:")
    print(f"  raw     -> {raw_path}")
    print(f"  summary -> {summary_path}")


if __name__ == "__main__":
    main()
