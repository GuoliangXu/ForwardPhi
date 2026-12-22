"""Compare exact and sampled Shapley credit on fixed trajectories."""

from __future__ import annotations

import argparse
import math
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO))

from experiments.benchmarks import BENCHES  # noqa: E402
from saci.inference.info_gain import entropy, expected_info_gain_query  # noqa: E402


def cardinality(bn, variable: str) -> int:
    if hasattr(bn, "cardinalities"):
        return int(bn.cardinalities[variable])
    return 2


def expected_utility_for_set(bn, variables: tuple[str, ...]) -> float:
    """Compute H(d) - E_x H(d | variables=x) by chain-rule enumeration."""
    if not variables:
        return 0.0

    h0 = entropy(bn.posterior({}))
    expected_h = 0.0
    ranges = [range(cardinality(bn, v)) for v in variables]

    for values in product(*ranges):
        obs = {}
        p = 1.0
        for v, val in zip(variables, values):
            marg = bn.evidence_marginal(v, obs)
            p *= float(marg[val])
            obs[v] = int(val)
        if p <= 1e-12:
            continue
        expected_h += p * entropy(bn.posterior(obs))

    return h0 - expected_h


def candidate_combinations(
    observable: list[str],
    singleton_ig: dict[str, float],
    budget: int,
    max_combos: int,
    top_k: int,
) -> tuple[list[tuple[str, ...]], str]:
    total = sum(math.comb(len(observable), r) for r in range(2, budget + 1))
    if total <= max_combos:
        pool = observable
        mode = "all"
    else:
        pool = sorted(observable, key=lambda x: singleton_ig[x], reverse=True)[:top_k]
        mode = f"top{top_k}_by_singleton_ig"

    combos: list[tuple[str, ...]] = []
    for r in range(2, min(budget, len(pool)) + 1):
        combos.extend(combinations(pool, r))
    return combos, mode


def compute_synergy_for_bench(
    bench: str,
    max_combos: int,
    top_k: int,
) -> dict:
    cfg = BENCHES[bench]
    bn = cfg["factory"]()
    budget = int(cfg["budget"])
    observable = sorted(bn.observable)

    singleton_ig = {v: expected_info_gain_query(bn, {}, v) for v in observable}
    combos, mode = candidate_combinations(
        observable,
        singleton_ig,
        budget,
        max_combos,
        top_k,
    )

    rows = []
    best = None
    for combo in combos:
        utility = expected_utility_for_set(bn, combo)
        singleton_sum = sum(singleton_ig[v] for v in combo)
        synergy = utility - singleton_sum
        if not np.isfinite(utility) or not np.isfinite(synergy):
            continue
        row = dict(
            combo=";".join(combo),
            size=len(combo),
            utility=utility,
            singleton_sum=singleton_sum,
            synergy=synergy,
        )
        rows.append(row)
        if best is None or synergy > best["synergy"]:
            best = row

    if rows:
        synergies = np.array([r["synergy"] for r in rows], dtype=float)
        utilities = np.array([r["utility"] for r in rows], dtype=float)
        best_utility_idx = int(np.argmax(utilities))
        best_utility = rows[best_utility_idx]
    else:
        synergies = np.zeros(0)
        best = dict(combo="", size=0, utility=0.0, singleton_sum=0.0, synergy=0.0)
        best_utility = best

    return dict(
        benchmark=bench,
        budget=budget,
        n_observable=len(observable),
        combo_mode=mode,
        n_combos=len(rows),
        mean_singleton_ig=float(np.mean(list(singleton_ig.values()))),
        max_singleton_ig=float(np.max(list(singleton_ig.values()))),
        max_synergy=max(0.0, float(best["synergy"])),
        raw_max_synergy=float(best["synergy"]),
        mean_synergy=float(np.mean(synergies)) if len(synergies) else 0.0,
        positive_synergy_frac=float(np.mean(synergies > 0.0))
        if len(synergies)
        else 0.0,
        best_synergy_set=best["combo"],
        best_synergy_utility=float(best["utility"]),
        best_synergy_singleton_sum=float(best["singleton_sum"]),
        best_utility_set=best_utility["combo"],
        best_utility=float(best_utility["utility"]),
        best_utility_synergy=float(best_utility["synergy"]),
    )


def t_critical_95(n: int) -> float:
    # Small lookup avoids adding scipy as a hard dependency for one number.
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


def summarize_results(results_path: Path, synergy_df: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_csv(results_path)
    phi = df[df.method == "saci_phi"].copy()
    phi_summary = (
        phi.groupby("benchmark")
        .agg(
            saci_phi_mean=("accuracy", "mean"),
            saci_phi_std=("accuracy", "std"),
            saci_phi_n=("accuracy", "count"),
            q_mean=("avg_queries", "mean"),
            train_s_mean=("train_seconds", "mean"),
        )
        .reset_index()
    )
    phi_summary["saci_phi_se"] = phi_summary["saci_phi_std"] / np.sqrt(
        phi_summary["saci_phi_n"]
    )
    phi_summary["saci_phi_ci95"] = [
        t_critical_95(int(n)) * se
        for n, se in zip(phi_summary["saci_phi_n"], phi_summary["saci_phi_se"])
    ]

    base = df[df.method != "saci_phi"].copy()
    base_wide = base.pivot_table(
        index="benchmark",
        columns="method",
        values="accuracy",
        aggfunc="mean",
    ).reset_index()

    out = synergy_df.merge(phi_summary, on="benchmark", how="left")
    out = out.merge(base_wide, on="benchmark", how="left")
    if "greedy_voi" in out:
        out["delta_greedy"] = out["saci_phi_mean"] - out["greedy_voi"]
    if "mcts" in out:
        out["delta_mcts"] = out["saci_phi_mean"] - out["mcts"]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benches",
        default="r4_parity,pair_d3,pair_d4,deep_chain_n6,strong_confounded,child,insurance",
    )
    parser.add_argument("--max-combos", type=int, default=5000)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument(
        "--results",
        default="results/saci_phi/saci_phi_robust_1000.csv",
    )
    parser.add_argument(
        "--out-synergy",
        default="results/saci_phi/saci_phi_synergy.csv",
    )
    parser.add_argument(
        "--out-summary",
        default="results/saci_phi/saci_phi_robust_synergy_summary.csv",
    )
    args = parser.parse_args()

    benches = [b.strip() for b in args.benches.split(",") if b.strip()]
    rows = []
    for bench in benches:
        print(f"=== synergy: {bench} ===")
        row = compute_synergy_for_bench(bench, args.max_combos, args.top_k)
        rows.append(row)
        print(
            f"  max_syn={row['max_synergy']:.4f} "
            f"best={row['best_synergy_set']} mode={row['combo_mode']}"
        )

    synergy_df = pd.DataFrame(rows)
    synergy_path = _REPO / args.out_synergy
    synergy_path.parent.mkdir(parents=True, exist_ok=True)
    synergy_df.to_csv(synergy_path, index=False)
    print(f"\nSaved synergy -> {synergy_path}")

    results_path = _REPO / args.results
    if results_path.exists():
        summary = summarize_results(results_path, synergy_df)
        summary_path = _REPO / args.out_summary
        summary.to_csv(summary_path, index=False)
        print(f"Saved joined summary -> {summary_path}")

        cols = [
            "benchmark",
            "max_synergy",
            "saci_phi_mean",
            "saci_phi_ci95",
            "greedy_voi",
            "mcts",
            "delta_greedy",
            "delta_mcts",
        ]
        cols = [c for c in cols if c in summary.columns]
        print("\nJoined summary:")
        print(summary[cols].to_string(index=False))

        if "delta_greedy" in summary:
            valid = summary[["max_synergy", "delta_greedy"]].dropna()
            if len(valid) >= 3:
                corr = valid["max_synergy"].corr(valid["delta_greedy"])
                rank_corr = (
                    valid["max_synergy"].rank().corr(valid["delta_greedy"].rank())
                )
                print(
                    f"\nCorrelation max_synergy vs delta_greedy: "
                    f"pearson={corr:.3f}, spearman={rank_corr:.3f}"
                )
    else:
        print(f"Results CSV not found, skipped join: {results_path}")


if __name__ == "__main__":
    main()
