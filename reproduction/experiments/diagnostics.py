"""Compute budgeted synergy by enumerating observable values."""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO))

from experiments.benchmarks import BENCHES, train_saci_phi  # noqa: E402
from experiments.adapters import (  # noqa: E402
    evaluation_start,
    LiteraturePolicyAgent,
    train_method as train_literature_method,
)
from experiments.synthetic_synergy import compute_synergy_for_bench  # noqa: E402
from saci.agents import (
    GreedyVOIAgent,
    MCTSAgent,
    OracleAgent,
    RandomAgent,
    SACITabularAgent,
)  # noqa: E402
from saci.algorithms.shapley_grpo import evidence_utility, shapley_evidence_credits  # noqa: E402
from saci.inference.info_gain import expected_info_gain_query  # noqa: E402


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


def critical_set_for_bench(
    bench: str, max_combos: int, top_k: int
) -> tuple[list[str], dict]:
    row = compute_synergy_for_bench(bench, max_combos=max_combos, top_k=top_k)
    critical = parse_csv(row["best_synergy_set"].replace(";", ","))
    return critical, row


def make_saci_agent_from_theta(theta, bn, budget: int, seed: int):
    agent = SACITabularAgent(bn, budget, seed=seed, min_commit_queries=budget)
    n_actions = agent.n_actions
    theta_copy = defaultdict(lambda: np.zeros(n_actions, dtype=float))
    for k, v in theta.items():
        theta_copy[k] = v.copy()
    agent.theta = theta_copy
    agent._train_mode = False
    return agent


def evaluate_mechanism(
    bench: str,
    method: str,
    make_agent,
    bn_factory,
    budget: int,
    critical: list[str],
    n_trials: int,
    seed_base: int,
    train_seed: int,
    eval_seed_idx: int,
    train_seconds: float,
) -> dict:
    correct = 0
    n_queries = 0
    complete = 0
    hit_frac_sum = 0.0
    key_query_sum = 0
    utility_sum = 0.0
    mechanism_complete_sum = 0.0
    mechanism_hit_sum = 0.0
    parity_feature_frac_sum = 0.0
    decoy_query_frac_sum = 0.0
    t0 = time.time()
    critical_set = set(critical)

    for trial in range(n_trials):
        bn = bn_factory()
        seed = seed_base + trial
        bn.seed(seed)
        true = bn.sample()
        agent = make_agent(bn, budget, seed)
        ep = agent.run_episode(true)

        queries = list(ep["queries"])
        queried = set(queries)
        obs_items = tuple((q, int(ep["observations"][q])) for q in queries)

        correct += int(ep["correct"])
        n_queries += int(ep["n_queries"])
        if critical_set and critical_set.issubset(queried):
            complete += 1
        hits = len(queried & critical_set)
        key_query_sum += hits
        hit_frac_sum += hits / max(len(critical_set), 1)
        utility_sum += evidence_utility(bn, obs_items)

        pattern = pattern_metrics(bench, queries, budget, critical_set)
        mechanism_complete_sum += pattern["mechanism_complete"]
        mechanism_hit_sum += pattern["mechanism_hit"]
        parity_feature_frac_sum += pattern["parity_feature_frac"]
        decoy_query_frac_sum += pattern["decoy_query_frac"]

    eval_seconds = time.time() - t0
    return dict(
        benchmark=bench,
        method=method,
        train_seed=train_seed,
        eval_seed_idx=eval_seed_idx,
        accuracy=correct / n_trials,
        avg_queries=n_queries / n_trials,
        critical_set=";".join(critical),
        critical_set_size=len(critical),
        critical_complete_rate=complete / n_trials,
        critical_hit_frac=hit_frac_sum / n_trials,
        mechanism_complete_rate=mechanism_complete_sum / n_trials,
        mechanism_hit_frac=mechanism_hit_sum / n_trials,
        parity_feature_frac=parity_feature_frac_sum / n_trials,
        decoy_query_frac=decoy_query_frac_sum / n_trials,
        avg_critical_queries=key_query_sum / n_trials,
        final_utility_mean=utility_sum / n_trials,
        train_seconds=train_seconds,
        eval_seconds=eval_seconds,
        eval_trials=n_trials,
        budget=budget,
    )


def pattern_metrics(
    bench: str,
    queries: list[str],
    budget: int,
    critical_set: set[str],
) -> dict[str, float]:
    """Benchmark-specific mechanism metric.

    For R4 parity there are multiple equivalent high-synergy variable sets, so
    exact match to one `best_synergy_set` is too strict.  The mechanism claim is
    that the policy queries parity variables and balances the two parity groups.
    Pair tasks have a unique key pair H1/H2.  Other tasks fall back to the exact
    synergy-set hit metric.
    """
    if bench == "r4_parity":
        parity = [q for q in queries if q.startswith("F_")]
        decoys = [q for q in queries if q.startswith("D")]
        group_counts: dict[str, int] = {}
        for q in parity:
            parts = q.split("_")
            if len(parts) >= 3:
                group_counts[parts[1]] = group_counts.get(parts[1], 0) + 1
        complete = float(
            group_counts.get("0", 0) >= 2 and group_counts.get("1", 0) >= 2
        )
        return {
            "mechanism_complete": complete,
            "mechanism_hit": len(parity) / max(budget, 1),
            "parity_feature_frac": len(parity) / max(budget, 1),
            "decoy_query_frac": len(decoys) / max(budget, 1),
        }

    if bench.startswith("pair_d"):
        queried = set(queries)
        hits = len(queried & {"H1", "H2"})
        return {
            "mechanism_complete": float({"H1", "H2"}.issubset(queried)),
            "mechanism_hit": hits / 2.0,
            "parity_feature_frac": 0.0,
            "decoy_query_frac": sum(q.startswith("D") for q in queries)
            / max(budget, 1),
        }

    queried = set(queries)
    hits = len(queried & critical_set)
    return {
        "mechanism_complete": float(
            bool(critical_set) and critical_set.issubset(queried)
        ),
        "mechanism_hit": hits / max(len(critical_set), 1),
        "parity_feature_frac": 0.0,
        "decoy_query_frac": sum(q.startswith("D") for q in queries) / max(budget, 1),
    }


def summarize_mechanism(raw: pd.DataFrame) -> pd.DataFrame:
    summary = raw.groupby(["benchmark", "method"], as_index=False).agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        accuracy_n=("accuracy", "count"),
        critical_complete_mean=("critical_complete_rate", "mean"),
        critical_hit_frac_mean=("critical_hit_frac", "mean"),
        mechanism_complete_mean=("mechanism_complete_rate", "mean"),
        mechanism_hit_frac_mean=("mechanism_hit_frac", "mean"),
        parity_feature_frac_mean=("parity_feature_frac", "mean"),
        decoy_query_frac_mean=("decoy_query_frac", "mean"),
        avg_critical_queries_mean=("avg_critical_queries", "mean"),
        final_utility_mean=("final_utility_mean", "mean"),
        avg_queries_mean=("avg_queries", "mean"),
        train_seconds_mean=("train_seconds", "mean"),
        eval_seconds_mean=("eval_seconds", "mean"),
        eval_trials=("eval_trials", "first"),
        critical_set=("critical_set", "first"),
    )
    summary["accuracy_se"] = summary["accuracy_std"] / np.sqrt(summary["accuracy_n"])
    summary["accuracy_ci95"] = [
        t_critical_95(int(n)) * se
        for n, se in zip(summary["accuracy_n"], summary["accuracy_se"])
    ]
    summary["eval_ms_per_trial"] = (
        1000.0 * summary["eval_seconds_mean"] / summary["eval_trials"]
    )
    return summary


def run_mechanism(
    args, benches: list[str], synergy_rows: dict[str, dict]
) -> pd.DataFrame:
    rows: list[dict] = []
    methods = parse_csv(args.methods)
    lit_methods = {"gdfs_learned_cmi", "xrank_style", "aco_empirical_oracle"}
    lit_args = SimpleNamespace(
        train_samples=args.lit_train_samples,
        mlp_max_iter=args.lit_mlp_max_iter,
        hidden=args.lit_hidden,
        aco_min_count=args.aco_min_count,
    )

    for bench in benches:
        cfg = BENCHES[bench]
        bn_factory = cfg["factory"]
        budget = int(cfg["budget"])
        critical = parse_csv(synergy_rows[bench]["best_synergy_set"].replace(";", ","))
        eval_seed = int(cfg["eval_seed"])
        print(
            f"\n=== mechanism: {bench} | budget={budget} | critical={critical} ===",
            flush=True,
        )

        for method in methods:
            if method == "saci_phi":
                for train_seed in range(args.train_seeds):
                    theta, train_seconds, n_states = train_saci_phi(
                        bn_factory,
                        budget,
                        int(cfg["episodes"]),
                        train_seed,
                    )
                    for eval_seed_idx in range(args.eval_seeds):
                        seed_base = (
                            eval_seed + train_seed * 1_000_000 + eval_seed_idx * 100_000
                        )
                        row = evaluate_mechanism(
                            bench,
                            method,
                            lambda bn, b, s, _theta=theta: make_saci_agent_from_theta(
                                _theta,
                                bn,
                                b,
                                s,
                            ),
                            bn_factory,
                            budget,
                            critical,
                            args.eval_trials,
                            seed_base,
                            train_seed,
                            eval_seed_idx,
                            train_seconds,
                        )
                        row["n_states"] = n_states
                        rows.append(row)
                        print(
                            f"  {method:22s} train={train_seed} eval={eval_seed_idx} "
                            f"acc={row['accuracy']:.3f} complete={row['critical_complete_rate']:.3f} "
                            f"hit={row['critical_hit_frac']:.3f} eval={row['eval_seconds']:.1f}s",
                            flush=True,
                        )
                continue

            if method in lit_methods:
                for train_seed in range(args.lit_train_seeds):
                    t0 = time.time()
                    model = train_literature_method(
                        method,
                        bn_factory,
                        budget,
                        args.lit_train_samples,
                        1_000_000 * train_seed + eval_seed,
                        lit_args,
                    )
                    if not hasattr(model, "method"):
                        model.method = method
                    train_seconds = time.time() - t0
                    for eval_seed_idx in range(args.eval_seeds):
                        seed_base = evaluation_start(
                            eval_seed,
                            train_seed,
                            eval_seed_idx,
                            train_count=args.lit_train_seeds,
                            train_size=args.lit_train_samples,
                            eval_count=args.eval_seeds,
                            eval_size=args.eval_trials,
                        )
                        row = evaluate_mechanism(
                            bench,
                            method,
                            lambda bn, b, s, _model=model: LiteraturePolicyAgent(
                                bn,
                                b,
                                _model,
                                s,
                            ),
                            bn_factory,
                            budget,
                            critical,
                            args.eval_trials,
                            seed_base,
                            train_seed,
                            eval_seed_idx,
                            train_seconds,
                        )
                        rows.append(row)
                        print(
                            f"  {method:22s} train={train_seed} eval={eval_seed_idx} "
                            f"acc={row['accuracy']:.3f} complete={row['critical_complete_rate']:.3f} "
                            f"hit={row['critical_hit_frac']:.3f} eval={row['eval_seconds']:.1f}s",
                            flush=True,
                        )
                continue

            factories = {
                "random": lambda bn, b, s: RandomAgent(bn, b, seed=s),
                "oracle_cmi_greedy_voi": lambda bn, b, s: GreedyVOIAgent(bn, b, seed=s),
                "mcts_voi_sims_100": lambda bn, b, s: MCTSAgent(
                    bn,
                    b,
                    seed=s,
                    n_simulations=100,
                ),
                "mcts_voi_sims_20": lambda bn, b, s: MCTSAgent(
                    bn,
                    b,
                    seed=s,
                    n_simulations=20,
                ),
                "exact_nonmyopic_oracle": lambda bn, b, s: OracleAgent(bn, b, seed=s),
            }
            if method not in factories:
                raise ValueError(f"Unknown diagnostic method: {method}")
            if method == "exact_nonmyopic_oracle" and not bool(
                cfg.get("oracle", False)
            ):
                print(f"  skip {method}: exact oracle disabled for {bench}", flush=True)
                continue
            for eval_seed_idx in range(args.eval_seeds):
                seed_base = eval_seed + eval_seed_idx * 100_000
                row = evaluate_mechanism(
                    bench,
                    method,
                    factories[method],
                    bn_factory,
                    budget,
                    critical,
                    args.eval_trials,
                    seed_base,
                    train_seed=-1,
                    eval_seed_idx=eval_seed_idx,
                    train_seconds=0.0,
                )
                rows.append(row)
                print(
                    f"  {method:22s} eval={eval_seed_idx} "
                    f"acc={row['accuracy']:.3f} complete={row['critical_complete_rate']:.3f} "
                    f"hit={row['critical_hit_frac']:.3f} eval={row['eval_seconds']:.1f}s",
                    flush=True,
                )

    return pd.DataFrame(rows)


def run_credit_diagnostic(
    benches: list[str],
    synergy_rows: dict[str, dict],
    n_samples: int,
) -> pd.DataFrame:
    rows = []
    for bench in benches:
        cfg = BENCHES[bench]
        bn_factory = cfg["factory"]
        critical = parse_csv(synergy_rows[bench]["best_synergy_set"].replace(";", ","))
        if not critical:
            continue
        singleton_eigs = []
        singleton_utils = []
        shapley_means = []
        shapley_sums = []
        total_utils = []
        efficiency_errs = []
        per_var_credit: dict[str, list[float]] = {v: [] for v in critical}

        bn0 = bn_factory()
        eig_by_var = {v: expected_info_gain_query(bn0, {}, v) for v in critical}

        for i in range(n_samples):
            bn = bn_factory()
            bn.seed(int(cfg["eval_seed"]) + 50_000 + i)
            true = bn.sample()
            evidence = [(v, int(true[v])) for v in critical]
            credits = shapley_evidence_credits(bn, evidence)
            total = evidence_utility(bn, tuple(evidence))
            single = [evidence_utility(bn, (ev,)) for ev in evidence]

            singleton_eigs.append(float(np.mean([eig_by_var[v] for v in critical])))
            singleton_utils.append(float(np.mean(single)))
            shapley_means.append(float(np.mean(credits)))
            shapley_sums.append(float(np.sum(credits)))
            total_utils.append(float(total))
            efficiency_errs.append(abs(float(np.sum(credits)) - float(total)))
            for (v, _), credit in zip(evidence, credits):
                per_var_credit[v].append(float(credit))

        row = dict(
            benchmark=bench,
            critical_set=";".join(critical),
            critical_set_size=len(critical),
            max_synergy=float(synergy_rows[bench]["max_synergy"]),
            singleton_eig_mean=float(np.mean(singleton_eigs)),
            singleton_realized_utility_mean=float(np.mean(singleton_utils)),
            shapley_credit_mean=float(np.mean(shapley_means)),
            shapley_sum_mean=float(np.mean(shapley_sums)),
            total_utility_mean=float(np.mean(total_utils)),
            shapley_efficiency_error_max=float(np.max(efficiency_errs)),
            n_samples=n_samples,
        )
        for v in critical:
            row[f"credit_{v}_mean"] = float(np.mean(per_var_credit[v]))
        rows.append(row)
        print(
            f"=== credit: {bench} | singleton_eig={row['singleton_eig_mean']:.4f} "
            f"shapley_mean={row['shapley_credit_mean']:.4f} "
            f"total={row['total_utility_mean']:.4f} ===",
            flush=True,
        )
    return pd.DataFrame(rows)


def runtime_from_mechanism(summary: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "benchmark",
        "method",
        "train_seconds_mean",
        "eval_seconds_mean",
        "eval_trials",
        "eval_ms_per_trial",
        "accuracy_mean",
        "critical_complete_mean",
    ]
    out = summary[cols].copy()
    out["runtime_note"] = np.where(
        out["train_seconds_mean"] > 0,
        "learned policy: train once, then cheap inference",
        "planning/myopic baseline: no training cost",
    )
    out.loc[out["method"].str.contains("mcts|oracle", regex=True), "runtime_note"] = (
        "planner: cost paid at evaluation/action time"
    )
    out.loc[out["method"].eq("aco_empirical_oracle"), "runtime_note"] = (
        "empirical data oracle: cheap training, recursive cached planning"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benches",
        default="r4_parity,pair_d3,pair_d4,deep_chain_n6,strong_confounded",
    )
    parser.add_argument(
        "--methods",
        default=(
            "saci_phi,oracle_cmi_greedy_voi,mcts_voi_sims_100,"
            "gdfs_learned_cmi,xrank_style,aco_empirical_oracle"
        ),
    )
    parser.add_argument("--train-seeds", type=int, default=3)
    parser.add_argument("--lit-train-seeds", type=int, default=3)
    parser.add_argument("--eval-seeds", type=int, default=3)
    parser.add_argument("--eval-trials", type=int, default=300)
    parser.add_argument("--credit-samples", type=int, default=300)
    parser.add_argument("--max-combos", type=int, default=5000)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--lit-train-samples", type=int, default=3000)
    parser.add_argument("--lit-mlp-max-iter", type=int, default=120)
    parser.add_argument("--lit-hidden", type=int, default=96)
    parser.add_argument("--aco-min-count", type=int, default=12)
    parser.add_argument(
        "--out-dir",
        default="results/saci_phi",
    )
    args = parser.parse_args()

    benches = parse_csv(args.benches)
    out_dir = _REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    synergy_rows: dict[str, dict] = {}
    for bench in benches:
        critical, row = critical_set_for_bench(bench, args.max_combos, args.top_k)
        synergy_rows[bench] = row
        print(
            f"synergy {bench}: max={row['max_synergy']:.4f} critical={critical}",
            flush=True,
        )

    mechanism_raw = run_mechanism(args, benches, synergy_rows)
    mechanism_raw_path = out_dir / "saci_phi_mechanism_diagnostic_raw.csv"
    mechanism_raw.to_csv(mechanism_raw_path, index=False)

    mechanism_summary = summarize_mechanism(mechanism_raw)
    mechanism_summary_path = out_dir / "saci_phi_mechanism_diagnostic_summary.csv"
    mechanism_summary.to_csv(mechanism_summary_path, index=False)

    credit_df = run_credit_diagnostic(benches, synergy_rows, args.credit_samples)
    credit_path = out_dir / "saci_phi_credit_diagnostic.csv"
    credit_df.to_csv(credit_path, index=False)

    runtime_df = runtime_from_mechanism(mechanism_summary)
    runtime_path = out_dir / "saci_phi_runtime_diagnostic.csv"
    runtime_df.to_csv(runtime_path, index=False)

    print("\nSaved:")
    print(f"  mechanism raw     -> {mechanism_raw_path}")
    print(f"  mechanism summary -> {mechanism_summary_path}")
    print(f"  credit diagnostic -> {credit_path}")
    print(f"  runtime diagnostic -> {runtime_path}")


if __name__ == "__main__":
    main()
