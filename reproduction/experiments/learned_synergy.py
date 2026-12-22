"""Calculate expected set information and synergy under a fitted network."""

from __future__ import annotations

import argparse
import math
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from experiments.tabular import (  # noqa: E402
    LOADERS,
    encode_split,
    learn_tan_bn,
)
from experiments.learned_bn import (  # noqa: E402
    BENCHES as PUBLIC_BENCHES,
    sample_split,
)


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def t_critical_95(n: int) -> float:
    return {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(n, 1.96)


def exact_mutual_information(bn, variables: tuple[str, ...]) -> float:
    """Return I(target; variables) in bits under a CategoricalBN."""
    if not variables:
        return 0.0

    if bn._exact_inference:
        joint = bn.joint()
        keep = {bn.target, *variables}
        axes = tuple(i for i, node in enumerate(bn.nodes) if node not in keep)
        values = joint.sum(axis=axes) if axes else joint.copy()
        remaining = [node for node in bn.nodes if node in keep]
    else:
        if bn._ve_backend is None:
            bn._build_ve_backend()
        factor = bn._ve_backend.query(
            variables=[bn.target, *variables],
            show_progress=False,
        )
        values = np.asarray(factor.values, dtype=float)
        remaining = list(factor.variables)

    target_axis = remaining.index(bn.target)
    values = np.moveaxis(values, target_axis, 0)
    total = float(values.sum())
    if total <= 0.0:
        return 0.0
    values = values / total
    p_target = values.sum(axis=tuple(range(1, values.ndim)), keepdims=True)
    p_features = values.sum(axis=0, keepdims=True)
    denom = p_target * p_features
    mask = (values > 0.0) & (denom > 0.0)
    return float(np.sum(values[mask] * np.log2(values[mask] / denom[mask])))


def compute_model_synergy(
    *,
    bn,
    budgets: list[int],
    top_k: int,
    source: str,
    benchmark: str,
    seed: int,
) -> list[dict]:
    observables = sorted(bn.observable)
    singleton_ig = {
        variable: exact_mutual_information(bn, (variable,)) for variable in observables
    }
    pool = sorted(
        observables,
        key=lambda variable: (-singleton_ig[variable], variable),
    )[: min(top_k, len(observables))]
    max_budget = min(max(budgets), len(pool))

    subset_rows: list[dict] = []
    started = time.perf_counter()
    for size in range(2, max_budget + 1):
        for subset in combinations(pool, size):
            utility = exact_mutual_information(bn, subset)
            singleton_sum = sum(singleton_ig[variable] for variable in subset)
            subset_rows.append(
                {
                    "subset": ";".join(subset),
                    "size": size,
                    "utility": utility,
                    "singleton_sum": singleton_sum,
                    "raw_synergy": utility - singleton_sum,
                }
            )

    elapsed = time.perf_counter() - started
    output: list[dict] = []
    for budget in budgets:
        feasible = [row for row in subset_rows if row["size"] <= budget]
        best = max(feasible, key=lambda row: row["raw_synergy"])
        raw_values = np.asarray(
            [row["raw_synergy"] for row in feasible],
            dtype=float,
        )
        output.append(
            {
                "source": source,
                "benchmark": benchmark,
                "seed": seed,
                "budget": budget,
                "n_observable": len(observables),
                "top_k": len(pool),
                "combo_mode": f"top{len(pool)}_by_singleton_ig",
                "n_combos": len(feasible),
                "max_synergy": max(0.0, float(best["raw_synergy"])),
                "raw_max_synergy": float(best["raw_synergy"]),
                "best_synergy_set": best["subset"],
                "best_synergy_size": int(best["size"]),
                "best_synergy_utility": float(best["utility"]),
                "best_synergy_singleton_sum": float(best["singleton_sum"]),
                "mean_synergy": float(raw_values.mean()),
                "positive_synergy_frac": float((raw_values > 0.0).mean()),
                "mean_singleton_ig": float(np.mean(list(singleton_ig.values()))),
                "max_singleton_ig": float(np.max(list(singleton_ig.values()))),
                "pool": ";".join(pool),
                "compute_seconds": elapsed,
            }
        )
    return output


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    summary = raw.groupby(
        [
            "source",
            "benchmark",
            "budget",
            "n_observable",
            "top_k",
            "combo_mode",
        ],
        as_index=False,
    ).agg(
        max_synergy_mean=("max_synergy", "mean"),
        max_synergy_std=("max_synergy", "std"),
        max_synergy_n=("max_synergy", "count"),
        raw_max_synergy_mean=("raw_max_synergy", "mean"),
        positive_synergy_frac_mean=("positive_synergy_frac", "mean"),
        mean_singleton_ig_mean=("mean_singleton_ig", "mean"),
        max_singleton_ig_mean=("max_singleton_ig", "mean"),
        n_combos=("n_combos", "first"),
        compute_seconds_mean=("compute_seconds", "mean"),
    )
    summary["max_synergy_ci95"] = [
        (t_critical_95(int(n)) * float(std) / math.sqrt(int(n)) if int(n) > 1 else 0.0)
        for std, n in zip(
            summary["max_synergy_std"],
            summary["max_synergy_n"],
        )
    ]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-datasets", default="ckd,ctgs,spambase")
    parser.add_argument("--real-budgets", default="3,5,7")
    parser.add_argument(
        "--public-benches",
        default="child,insurance,win95pts",
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--real-top-k", type=int, default=8)
    parser.add_argument("--public-top-k", type=int, default=12)
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--n-bins", type=int, default=4)
    parser.add_argument("--public-n-train", type=int, default=1000)
    parser.add_argument("--public-n-test", type=int, default=500)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO / "results/saci_phi/learned_synergy",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "learned_synergy_raw.csv"
    rows: list[dict] = []

    real_budgets = [int(value) for value in parse_csv(args.real_budgets)]
    for benchmark in parse_csv(args.real_datasets):
        data = LOADERS[benchmark]()
        for seed in range(args.seeds):
            split = encode_split(
                data,
                seed=seed,
                test_size=args.test_size,
                n_bins=args.n_bins,
            )
            bn = learn_tan_bn(split)
            print(
                f"=== real {benchmark} seed={seed} features={len(bn.observable)} ===",
                flush=True,
            )
            rows.extend(
                compute_model_synergy(
                    bn=bn,
                    budgets=real_budgets,
                    top_k=args.real_top_k,
                    source="real_train_only_tan",
                    benchmark=benchmark,
                    seed=seed,
                )
            )
            pd.DataFrame(rows).to_csv(raw_path, index=False)

    for benchmark in parse_csv(args.public_benches):
        spec = PUBLIC_BENCHES[benchmark]
        budget = int(spec["budget"])
        for seed in range(args.seeds):
            _, split = sample_split(
                spec["factory"],
                n_train=args.public_n_train,
                n_test=args.public_n_test,
                seed=100_000 * seed + 17,
            )
            bn = learn_tan_bn(split)
            print(
                f"=== public {benchmark} seed={seed} features={len(bn.observable)} ===",
                flush=True,
            )
            rows.extend(
                compute_model_synergy(
                    bn=bn,
                    budgets=[budget],
                    top_k=args.public_top_k,
                    source="public_train_only_tan",
                    benchmark=benchmark,
                    seed=seed,
                )
            )
            pd.DataFrame(rows).to_csv(raw_path, index=False)

    raw = pd.DataFrame(rows)
    summary = summarize(raw)
    summary_path = args.output_dir / "learned_synergy_summary.csv"
    summary.to_csv(summary_path, index=False)
    print("\n" + summary.to_string(index=False), flush=True)
    print(f"\nSaved raw: {raw_path}", flush=True)
    print(f"Saved summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
