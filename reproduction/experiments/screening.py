"""Measure how a one-step shortlist affects selection and accuracy."""

from __future__ import annotations

import argparse
import csv
import json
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
    LOADERS,
    encode_split,
    learn_tan_bn,
    row_to_state,
)
from saci.agents.forward_shapley import ForwardShapleyVOIAgent  # noqa: E402
from saci.agents.greedy_voi import GreedyVOIAgent  # noqa: E402
from saci.inference.info_gain import expected_info_gain_query  # noqa: E402


DEFAULT_WIDTHS = {
    "spambase": [6, 12, 24],
    "gas_sensor_drift": [6, 24, 64],
}


def parse_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_int_csv(value: str) -> list[int]:
    return [int(part) for part in parse_csv(value)]


def append_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def clear_inference_cache(bn) -> None:
    for attribute in ("_posterior_cache", "_marginal_cache"):
        cache = getattr(bn, attribute, None)
        if cache is not None:
            cache.clear()


def candidate_widths(
    dataset: str,
    n_features: int,
    budget: int,
    override: str,
) -> list[int]:
    if override:
        widths = parse_int_csv(override)
    else:
        widths = DEFAULT_WIDTHS[dataset]
    widths = [budget + 1, *widths]
    return sorted({min(max(int(k), 1), n_features) for k in widths})


def full_pool_episode(
    *,
    bn,
    case: dict[str, int],
    budget: int,
    seed: int,
    widths: list[int],
    n_features: int,
    n_rollouts: int,
) -> tuple[dict, list[dict], list[dict]]:
    agent = ForwardShapleyVOIAgent(
        bn,
        budget,
        seed=seed,
        n_rollouts=n_rollouts,
        exhaustive_sets_max=0,
        candidate_top_k=None,
        future_aggregation="max",
    )
    observations: dict[str, int] = {}
    queries: list[str] = []
    state_rows: list[dict] = []
    curve_rows: list[dict] = []

    for step in range(budget):
        candidates = [
            variable
            for variable in sorted(bn.observable)
            if variable not in observations
        ]
        one_step = {
            variable: float(expected_info_gain_query(bn, observations, variable))
            for variable in candidates
        }
        ig_order = sorted(
            candidates,
            key=lambda variable: (-one_step[variable], variable),
        )
        ig_rank = {variable: rank for rank, variable in enumerate(ig_order, start=1)}

        forward_scores: dict[str, float] = {}
        best_action = None
        best_score = -float("inf")
        remaining = budget - step
        for variable in candidates:
            residual = agent._forward_residual_score(
                observations,
                variable,
                remaining,
            )
            score = one_step[variable] + agent.residual_weight * residual
            forward_scores[variable] = float(score)
            if score > best_score:
                best_action = variable
                best_score = float(score)
        if best_action is None:
            break

        prefix_actions: list[str] = []
        prefix_scores: list[float] = []
        prefix_best_action = None
        prefix_best_score = -float("inf")
        for variable in ig_order:
            score = forward_scores[variable]
            if score > prefix_best_score:
                prefix_best_action = variable
                prefix_best_score = score
            prefix_actions.append(str(prefix_best_action))
            prefix_scores.append(float(prefix_best_score))

        for width in range(1, n_features + 1):
            effective_width = min(width, len(ig_order))
            shortlist_action = prefix_actions[effective_width - 1]
            shortlist_score = prefix_scores[effective_width - 1]
            curve_rows.append(
                {
                    "step": step,
                    "shortlist_width": width,
                    "full_action_recall": int(ig_rank[best_action] <= effective_width),
                    "action_agreement": int(shortlist_action == best_action),
                    "score_regret": max(
                        best_score - shortlist_score,
                        0.0,
                    ),
                }
            )

        for width in widths:
            shortlisted = ig_order[:width]
            shortlist_action = max(
                shortlisted,
                key=lambda variable: (
                    forward_scores[variable],
                    -ig_rank[variable],
                ),
            )
            state_rows.append(
                {
                    "step": step,
                    "n_observed": len(observations),
                    "n_available": len(candidates),
                    "shortlist_width": width,
                    "full_action": best_action,
                    "full_action_ig_rank": ig_rank[best_action],
                    "full_action_in_shortlist": int(best_action in shortlisted),
                    "shortlist_action": shortlist_action,
                    "action_agreement": int(shortlist_action == best_action),
                    "full_score": best_score,
                    "shortlist_score": forward_scores[shortlist_action],
                    "score_regret": max(
                        best_score - forward_scores[shortlist_action],
                        0.0,
                    ),
                }
            )

        queries.append(best_action)
        observations[best_action] = int(case[best_action])

    posterior = np.asarray(bn.posterior(observations), dtype=float)
    prediction = int(np.argmax(posterior))
    gold = int(case[bn.target])
    return (
        {
            "correct": int(prediction == gold),
            "n_queries": len(queries),
            "queries": ";".join(queries),
        },
        state_rows,
        curve_rows,
    )


def run_policy(
    *,
    bn,
    case: dict[str, int],
    budget: int,
    seed: int,
    n_rollouts: int,
    candidate_top_k: int | None,
) -> dict:
    agent = ForwardShapleyVOIAgent(
        bn,
        budget,
        seed=seed,
        n_rollouts=n_rollouts,
        exhaustive_sets_max=0,
        candidate_top_k=candidate_top_k,
        future_aggregation="max",
    )
    return agent.run_episode(case)


def run_greedy(*, bn, case: dict[str, int], budget: int, seed: int) -> dict:
    return GreedyVOIAgent(bn, budget, seed=seed).run_episode(case)


def t_ci95(values: pd.Series) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    tcrit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(n, 1.96)
    return float(tcrit * values.std(ddof=1) / math.sqrt(n))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=sorted(DEFAULT_WIDTHS),
        required=True,
    )
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--eval-trials", type=int, default=100)
    parser.add_argument("--n-bins", type=int, default=4)
    parser.add_argument("--forward-rollouts", type=int, default=4)
    parser.add_argument(
        "--shortlist-widths",
        default="",
        help="Comma-separated widths; defaults are dataset-specific.",
    )
    parser.add_argument(
        "--state-audit-only",
        action="store_true",
        help=(
            "Run the full-pool policy and all-width state screening curve, "
            "but skip the separate top-k and Greedy policy trajectories."
        ),
    )
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.output_dir / "screening_state_raw.csv"
    policy_path = args.output_dir / "screening_policy_raw.csv"
    curve_seed_path = args.output_dir / "screening_curve_per_seed.csv"
    manifest_path = args.output_dir / "screening_manifest.json"
    for path in [state_path, policy_path, curve_seed_path]:
        if path.exists():
            raise FileExistsError(f"Choose a fresh output directory: {path.parent}")

    data = LOADERS[args.dataset]()
    seeds = parse_int_csv(args.seeds)
    n_features = int(data.X.shape[1])
    widths = candidate_widths(
        args.dataset,
        n_features,
        args.budget,
        args.shortlist_widths,
    )
    manifest = {
        "dataset": args.dataset,
        "budget": args.budget,
        "seeds": seeds,
        "eval_trials_per_seed": args.eval_trials,
        "n_features": n_features,
        "n_bins": args.n_bins,
        "forward_rollouts": args.forward_rollouts,
        "shortlist_widths": widths,
        "state_audit_only": bool(args.state_audit_only),
        "diagnostic_widths": [1, n_features],
        "diagnostic_widths_note": (
            "Every integer width from 1 through the full pool is audited."
        ),
        "full_pool_width": n_features,
        "split_protocol": data.split_protocol,
        "screening_metric": ("one-step-IG rank of the full-pool Forward-Phi action"),
        "full_agent_equivalence_check": (
            "Exact query sequence and correctness on the first trajectory "
            "of every seed."
        ),
        "timing_protocol": (
            "Inference backend prebuilt; posterior/marginal caches cleared "
            "before every trajectory; CSV, cache clearing, and logging time "
            "excluded."
        ),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print(
        f"dataset={args.dataset} features={n_features} B={args.budget} "
        f"seeds={seeds} trials={args.eval_trials} widths={widths}+full",
        flush=True,
    )

    for seed in seeds:
        split = encode_split(
            data,
            seed=seed,
            test_size=args.test_size,
            n_bins=args.n_bins,
        )
        bn = learn_tan_bn(split)
        rng = np.random.default_rng(100_000 * seed + 10_000 * args.budget + 17)
        picks = rng.choice(
            len(split.X_test),
            size=args.eval_trials,
            replace=args.eval_trials > len(split.X_test),
        )
        cases = [row_to_state(split, int(idx)) for idx in picks]

        # Build the inference backend once, then give every policy an empty
        # posterior/marginal cache before timing.
        bn.posterior({})
        clear_inference_cache(bn)

        verification_seed = 100_000 * seed + 10_000 * args.budget + 1_000
        verification_episode, _, _ = full_pool_episode(
            bn=bn,
            case=cases[0],
            budget=args.budget,
            seed=verification_seed,
            widths=widths,
            n_features=n_features,
            n_rollouts=args.forward_rollouts,
        )
        clear_inference_cache(bn)
        reference = run_policy(
            bn=bn,
            case=cases[0],
            budget=args.budget,
            seed=verification_seed,
            n_rollouts=args.forward_rollouts,
            candidate_top_k=None,
        )
        reference_queries = ";".join(reference["queries"])
        if (
            verification_episode["queries"] != reference_queries
            or verification_episode["correct"] != reference["correct"]
        ):
            raise AssertionError(
                "Audited full-pool trajectory does not reproduce "
                "ForwardShapleyVOIAgent: "
                f"audit={verification_episode['queries']}/"
                f"{verification_episode['correct']} "
                f"reference={reference_queries}/{reference['correct']}"
            )
        clear_inference_cache(bn)

        full_elapsed = 0.0
        full_correct = 0
        curve_totals = {
            width: {
                "full_action_recall": 0.0,
                "action_agreement": 0.0,
                "score_regret": 0.0,
                "score_regret_max": 0.0,
                "n_states": 0,
            }
            for width in range(1, n_features + 1)
        }
        for trial, case in enumerate(cases):
            episode_seed = 100_000 * seed + 10_000 * args.budget + 1_000 + trial
            episode_started = time.perf_counter()
            episode, state_rows, curve_rows = full_pool_episode(
                bn=bn,
                case=case,
                budget=args.budget,
                seed=episode_seed,
                widths=widths,
                n_features=n_features,
                n_rollouts=args.forward_rollouts,
            )
            full_elapsed += time.perf_counter() - episode_started
            for row in curve_rows:
                totals = curve_totals[int(row["shortlist_width"])]
                totals["full_action_recall"] += float(row["full_action_recall"])
                totals["action_agreement"] += float(row["action_agreement"])
                totals["score_regret"] += float(row["score_regret"])
                totals["score_regret_max"] = max(
                    totals["score_regret_max"],
                    float(row["score_regret"]),
                )
                totals["n_states"] += 1
            full_correct += int(episode["correct"])
            append_rows(
                state_path,
                [
                    {
                        "dataset": args.dataset,
                        "seed": seed,
                        "trial": trial,
                        "budget": args.budget,
                        **row,
                    }
                    for row in state_rows
                ],
            )
            append_rows(
                policy_path,
                [
                    {
                        "dataset": args.dataset,
                        "seed": seed,
                        "trial": trial,
                        "budget": args.budget,
                        "policy": "full_pool",
                        "candidate_top_k": n_features,
                        "correct": episode["correct"],
                        "n_queries": episode["n_queries"],
                        "queries": episode["queries"],
                        "elapsed_seconds": np.nan,
                    }
                ],
            )
            clear_inference_cache(bn)
            if (trial + 1) % 10 == 0 or trial + 1 == args.eval_trials:
                print(
                    f"seed={seed} full {trial + 1}/{args.eval_trials} "
                    f"acc={full_correct / (trial + 1):.3f}",
                    flush=True,
                )
        append_rows(
            curve_seed_path,
            [
                {
                    "dataset": args.dataset,
                    "budget": args.budget,
                    "seed": seed,
                    "shortlist_width": width,
                    "full_action_recall": (
                        totals["full_action_recall"] / totals["n_states"]
                    ),
                    "action_agreement": (
                        totals["action_agreement"] / totals["n_states"]
                    ),
                    "score_regret_mean": (totals["score_regret"] / totals["n_states"]),
                    "score_regret_max": totals["score_regret_max"],
                    "n_states": totals["n_states"],
                }
                for width, totals in curve_totals.items()
            ],
        )

        # Replace the per-trial NaN runtime with the measured seed-level mean.
        policy_df = pd.read_csv(policy_path)
        mask = (
            (policy_df["dataset"] == args.dataset)
            & (policy_df["seed"] == seed)
            & (policy_df["budget"] == args.budget)
            & (policy_df["policy"] == "full_pool")
        )
        policy_df.loc[mask, "elapsed_seconds"] = full_elapsed / args.eval_trials
        policy_df.to_csv(policy_path, index=False)

        if not args.state_audit_only:
            for width in widths:
                clear_inference_cache(bn)
                elapsed = 0.0
                rows = []
                for trial, case in enumerate(cases):
                    episode_seed = 100_000 * seed + 10_000 * args.budget + 1_000 + trial
                    episode_started = time.perf_counter()
                    episode = run_policy(
                        bn=bn,
                        case=case,
                        budget=args.budget,
                        seed=episode_seed,
                        n_rollouts=args.forward_rollouts,
                        candidate_top_k=width,
                    )
                    elapsed += time.perf_counter() - episode_started
                    clear_inference_cache(bn)
                    rows.append(
                        {
                            "dataset": args.dataset,
                            "seed": seed,
                            "trial": trial,
                            "budget": args.budget,
                            "policy": f"top_{width}",
                            "candidate_top_k": width,
                            "correct": episode["correct"],
                            "n_queries": episode["n_queries"],
                            "queries": ";".join(episode["queries"]),
                            "elapsed_seconds": np.nan,
                        }
                    )
                for row in rows:
                    row["elapsed_seconds"] = elapsed / args.eval_trials
                append_rows(policy_path, rows)
                print(
                    f"seed={seed} top_{width} "
                    f"acc={np.mean([row['correct'] for row in rows]):.3f} "
                    f"sec/traj={elapsed / args.eval_trials:.3f}",
                    flush=True,
                )

            clear_inference_cache(bn)
            elapsed = 0.0
            greedy_rows = []
            for trial, case in enumerate(cases):
                episode_started = time.perf_counter()
                episode = run_greedy(
                    bn=bn,
                    case=case,
                    budget=args.budget,
                    seed=(100_000 * seed + 10_000 * args.budget + 1_000 + trial),
                )
                elapsed += time.perf_counter() - episode_started
                clear_inference_cache(bn)
                greedy_rows.append(
                    {
                        "dataset": args.dataset,
                        "seed": seed,
                        "trial": trial,
                        "budget": args.budget,
                        "policy": "greedy_voi",
                        "candidate_top_k": 0,
                        "correct": episode["correct"],
                        "n_queries": episode["n_queries"],
                        "queries": ";".join(episode["queries"]),
                        "elapsed_seconds": np.nan,
                    }
                )
            for row in greedy_rows:
                row["elapsed_seconds"] = elapsed / args.eval_trials
            append_rows(policy_path, greedy_rows)

    state_raw = pd.read_csv(state_path)
    state_seed = state_raw.groupby(
        ["dataset", "budget", "seed", "shortlist_width"],
        as_index=False,
    ).agg(
        full_action_recall=("full_action_in_shortlist", "mean"),
        action_agreement=("action_agreement", "mean"),
        score_regret_mean=("score_regret", "mean"),
        score_regret_max=("score_regret", "max"),
        full_action_ig_rank_mean=("full_action_ig_rank", "mean"),
        full_action_ig_rank_median=("full_action_ig_rank", "median"),
        full_action_ig_rank_max=("full_action_ig_rank", "max"),
        n_states=("step", "count"),
    )
    state_seed.to_csv(
        args.output_dir / "screening_state_per_seed.csv",
        index=False,
    )
    state_summary = state_seed.groupby(
        ["dataset", "budget", "shortlist_width"],
        as_index=False,
    ).agg(
        full_action_recall_mean=("full_action_recall", "mean"),
        action_agreement_mean=("action_agreement", "mean"),
        score_regret_mean=("score_regret_mean", "mean"),
        score_regret_max=("score_regret_max", "max"),
        full_action_ig_rank_mean=("full_action_ig_rank_mean", "mean"),
        full_action_ig_rank_median=("full_action_ig_rank_median", "mean"),
        full_action_ig_rank_max=("full_action_ig_rank_max", "max"),
        n_seeds=("seed", "count"),
        n_states=("n_states", "sum"),
    )
    for metric in [
        "full_action_recall",
        "action_agreement",
        "score_regret_mean",
    ]:
        ci = (
            state_seed.groupby(["dataset", "budget", "shortlist_width"])[metric]
            .apply(t_ci95)
            .rename(f"{metric}_ci95")
            .reset_index()
        )
        state_summary = state_summary.merge(
            ci,
            on=["dataset", "budget", "shortlist_width"],
            how="left",
        )
    state_summary.to_csv(
        args.output_dir / "screening_state_summary.csv",
        index=False,
    )

    curve_seed = pd.read_csv(curve_seed_path)
    curve_summary = curve_seed.groupby(
        ["dataset", "budget", "shortlist_width"],
        as_index=False,
    ).agg(
        full_action_recall_mean=("full_action_recall", "mean"),
        action_agreement_mean=("action_agreement", "mean"),
        score_regret_mean=("score_regret_mean", "mean"),
        score_regret_max=("score_regret_max", "max"),
        n_seeds=("seed", "count"),
        n_states=("n_states", "sum"),
    )
    for metric in [
        "full_action_recall",
        "action_agreement",
        "score_regret_mean",
    ]:
        ci = (
            curve_seed.groupby(["dataset", "budget", "shortlist_width"])[metric]
            .apply(t_ci95)
            .rename(f"{metric}_ci95")
            .reset_index()
        )
        curve_summary = curve_summary.merge(
            ci,
            on=["dataset", "budget", "shortlist_width"],
            how="left",
        )
    curve_summary.to_csv(
        args.output_dir / "screening_curve_summary.csv",
        index=False,
    )

    policy_raw = pd.read_csv(policy_path)
    policy_seed = policy_raw.groupby(
        [
            "dataset",
            "budget",
            "seed",
            "policy",
            "candidate_top_k",
        ],
        as_index=False,
    ).agg(
        accuracy=("correct", "mean"),
        avg_queries=("n_queries", "mean"),
        seconds_per_trajectory=("elapsed_seconds", "mean"),
        n_trials=("trial", "count"),
    )
    policy_seed.to_csv(
        args.output_dir / "screening_policy_per_seed.csv",
        index=False,
    )
    policy_summary = policy_seed.groupby(
        ["dataset", "budget", "policy", "candidate_top_k"],
        as_index=False,
    ).agg(
        accuracy_mean=("accuracy", "mean"),
        seconds_per_trajectory_mean=("seconds_per_trajectory", "mean"),
        n_seeds=("seed", "count"),
        n_trials_per_seed=("n_trials", "first"),
    )
    for metric in ["accuracy", "seconds_per_trajectory"]:
        ci = (
            policy_seed.groupby(["dataset", "budget", "policy", "candidate_top_k"])[
                metric
            ]
            .apply(t_ci95)
            .rename(f"{metric}_ci95")
            .reset_index()
        )
        policy_summary = policy_summary.merge(
            ci,
            on=["dataset", "budget", "policy", "candidate_top_k"],
            how="left",
        )
    policy_summary.to_csv(
        args.output_dir / "screening_policy_summary.csv",
        index=False,
    )
    print("\nState screening summary")
    print(state_summary.to_string(index=False), flush=True)
    print("\nPolicy summary")
    print(policy_summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
