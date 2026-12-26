"""Rebuild the paper tables from aggregate or per-run measurements.

This does not train models. See README.md for the separate experiment runners.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
PROBES = [
    "r4_parity",
    "pair_d3",
    "pair_d4",
    "pair_d6",
    "deep_chain_n6",
    "strong_confounded",
    "child",
    "insurance_top12",
    "win95pts_top12",
]


def summarize(frame, keys, metrics=("accuracy",), *, normal=False):
    """Use the sample SD, with one observation per seed or adapter seed pair."""
    groups = frame.groupby(keys, sort=False)
    n = groups.size()
    result = n.to_frame("n_runs")
    factor = (1.96 if normal else t.ppf(0.975, n - 1)) / np.sqrt(n)
    for metric in metrics:
        if not groups[metric].count().equals(n):
            raise ValueError(f"Missing values in {metric} for {keys}")
        result[metric] = groups[metric].mean()
        result[metric + "_ci95"] = groups[metric].std() * factor
    return result.reset_index()


def paired(frame, keys, metrics, forward="forward", greedy="greedy"):
    index = keys + ["seed"]
    left = frame[frame.method == forward].set_index(index, verify_integrity=True)[
        metrics
    ]
    right = frame[frame.method == greedy].set_index(index, verify_integrity=True)[
        metrics
    ]
    if left.empty or not left.index.sort_values().equals(right.index.sort_values()):
        raise ValueError(f"Unmatched seeds for {keys}")
    return summarize((left - right).reset_index(), keys, metrics)


def cube_tables(read):
    runs = read("cube")
    default = runs[(runs.K == 16) & (runs.M == 128)]
    main = runs[runs.variant == "one_step_forced_pool6"].copy()
    main["correct_block_pct"] = 100 * main.correct_block_rate
    yield "01", summarize(main, ["K", "M"], ["exact_accuracy", "correct_block_pct"])
    policies = summarize(default, ["variant"], ["exact_accuracy"]).rename(
        columns={
            "variant": "method",
            "exact_accuracy": "accuracy",
            "exact_accuracy_ci95": "accuracy_ci95",
        }
    )
    official = read("official_baselines").assign(n_runs=1)
    yield (
        "02",
        pd.concat([policies[policies.method != "legacy_proxy_forced_pool6"], official]),
    )
    variants = read("cube_variants")
    scores = summarize(variants, ["method"])
    reference = "mc_shapley_raw_pool6_16x128"
    yield (
        "03a",
        pd.concat(
            [
                policies[policies.method == "one_step_forced_pool6"],
                scores[
                    scores.method.isin(
                        ["mle_proxy", "mc_shapley_pool6_16x32", "immediate"]
                    )
                ],
            ]
        ),
    )
    gmm = read("gmm")
    metrics = ["exact_accuracy", "external_accuracy"]
    predictor = summarize(gmm, ["method"], metrics)
    diff = paired(gmm.assign(model="shared"), ["model"], metrics)
    matched = pd.concat(
        [predictor, diff.drop(columns="model").assign(method="paired_difference")]
    )
    yield "03b", matched
    yield "06_cube", summarize(read("cube_steps"), ["step"])
    yield (
        "07",
        scores[(scores.method == reference) | scores.method.str.contains("actor")],
    )
    yield "09", scores[scores.method.str.startswith("mc_shapley")]
    proxy = variants[variants.method == reference].set_index("seed").accuracy
    by_seed = default.pivot(index="seed", columns="variant", values="exact_accuracy")
    yield "10", by_seed.assign(proxy_A=proxy).reset_index()
    yield "11", main
    yield "12", read("cube_gap")
    yield "24", read("context")
    yield "25", matched
    fits = read("gmm_selection")
    fit_summary = summarize(fits, ["criterion"], metrics)
    components = (
        fits.sort_values("seed")
        .groupby("criterion")
        .selected_components.agg(lambda col: ";".join(map(str, col)))
    )
    yield "26", fit_summary.join(components, on="criterion")


def mechanism_tables(read):
    direct = summarize(read("direct"), ["benchmark", "method"])
    runs = read("adapters")
    if "schedule" not in runs or not runs.schedule.eq("disjoint").all():
        raise ValueError(
            "Use adapter records with disjoint training and evaluation seeds."
        )
    if runs.duplicated(["benchmark", "method", "train_seed", "eval_seed_idx"]).any():
        raise ValueError("Duplicate adapter evaluation batch.")
    adapters = summarize(runs, ["benchmark", "method"])
    corrected = read("bn_synergy")
    syn = read("synthetic_synergy").set_index("benchmark").max_synergy
    exact = corrected.set_index("benchmark").exact_full_observable_syn_b
    synergy = pd.concat([syn, exact])
    combined = pd.concat([direct, adapters])
    selected = combined[
        combined.method.isin(
            [
                "forward_saci_phi",
                "greedy_voi",
                "random",
                "xrank_style",
                "sefa_stochastic",
            ]
        )
    ]
    rows = selected.pivot(
        index="benchmark", columns="method", values=["accuracy", "accuracy_ci95"]
    ).loc[PROBES]
    rows.columns = [
        method + ("_ci95" if stat.endswith("ci95") else "")
        for stat, method in rows.columns
    ]
    rows["synergy_bits"] = synergy
    rows["delta_greedy"] = rows.forward_saci_phi - rows.greedy_voi
    yield "04", rows.reset_index()
    yield "06_r4", summarize(read("r4_steps"), ["method", "step"])
    ablation = read("utility_comparison")
    repeats = ablation.assign(accuracy=ablation.per_seed.str.split(";")).explode(
        "accuracy"
    )
    repeats.accuracy = repeats.accuracy.astype(float)
    yield "08", summarize(repeats, ["benchmark", "method", "n_trials"], normal=True)
    yield "13", summarize(read("trained"), ["benchmark", "method"])
    yield "14", corrected
    yield "15", read("credit")
    sampled = summarize(read("sampled"), ["benchmark", "method"])
    score = sampled.pivot(index="benchmark", columns="method", values="accuracy")
    sampled = sampled[sampled.method == "saci_phi_sampled"].set_index("benchmark")
    sampled["delta_greedy"] = sampled.accuracy - score.greedy_voi
    sampled["delta_grpo"] = sampled.accuracy - score.grpo_no_shapley
    sampled["synergy_bits"] = synergy
    yield "16", sampled.reset_index()
    public = summarize(read("public_policy"), ["benchmark", "method"])
    yield "17", pd.concat([public, adapters[adapters.benchmark.isin(public.benchmark)]])
    core = [name for name in PROBES[:6] if name != "pair_d6"]
    comparison = pd.concat([direct[direct.method == "forward_saci_phi"], adapters])
    yield "18", comparison[comparison.benchmark.isin(core)]
    yield "19a", read("runtime_trained")
    saf = read("saf")
    yield (
        "20",
        saf.assign(
            accuracy=saf.correct / saf.cases, avg_queries=saf.queries / saf.cases
        ),
    )
    budgets = summarize(read("budget"), ["benchmark", "budget", "method"], normal=True)
    # The B=6 Greedy run survives only in the original summary.
    yield (
        "21",
        pd.concat(
            [
                budgets.assign(source="per_seed"),
                read("budget_summary_only").assign(source="published_summary"),
            ]
        ),
    )
    scale = read("scaling")
    group = scale.groupby(["benchmark", "budget", "estimator", "permutations"])
    yield (
        "23",
        group.agg(
            seconds=("seconds", "mean"),
            n=("seconds", "size"),
            max_efficiency_error=("efficiency_error", "max"),
            mean_l1=("l1_error", "mean"),
            rank_corr=("rank_corr", "mean"),
        ).reset_index(),
    )


def learned_tables(read):
    real = read("real_data")
    tab = summarize(real, ["protocol", "metric", "budget", "method"], ["score", "ms"])
    b3 = tab[tab.budget == 3]
    yield "05", b3[b3.protocol != "gas_6"]
    yield "22", tab[tab.protocol.str.endswith("_tan")]
    yield "27", b3
    yield "27_pairs", paired(real[real.budget == 3], ["protocol", "metric"], ["score"])
    bn = read("learned_bn")
    bn["ms"] = bn.eval_seconds * 1000 / 300
    bn["protocol"] = bn.benchmark + "_" + bn.model_source
    yield "28", summarize(bn, ["benchmark", "model_source", "budget", "method"])
    particles = read("particles")
    particles["ms"] = particles.eval_seconds * 1000 / particles.eval_trials
    yield (
        "29",
        summarize(
            particles,
            ["benchmark", "inference", "n_particles", "budget"],
            ["accuracy", "posterior_tv", "map_agreement", "ms"],
        ),
    )
    particles["method"] = "forward"
    particles["protocol"] = particles.benchmark + "_" + particles.inference
    cube = (
        read("cube")
        .query("K == 16 and M == 128 and variant != 'legacy_proxy_forced_pool6'")
        .copy()
    )
    cube["method"], cube["protocol"] = "forward", cube.variant
    gmm = read("gmm").assign(protocol="cube_shared_gmm")
    learned = bn[
        (bn.model_source == "learned_tan")
        & bn.method.isin(["forward_phi", "greedy_voi"])
    ]
    times = pd.concat(
        [
            real[real.budget == 3],
            learned,
            particles,
            pd.concat([cube, gmm])
            .rename(columns={"milliseconds_per_trajectory": "ms"})
            .assign(budget=5),
        ]
    )
    yield "19b", times.groupby(["protocol", "method", "budget"]).ms.mean().reset_index()
    gas = read("gas_screening_widths_by_seed")
    widths = gas[
        (gas.shortlist_width.isin([6, 24, 64, 128]))
        | ((gas.budget == 3) & (gas.shortlist_width == 4))
    ]
    stats = (
        widths.groupby(["budget", "shortlist_width"])
        .agg(
            recall=("full_action_recall", "mean"),
            mean_loss=("score_regret_mean", "mean"),
            max_loss=("score_regret_max", "max"),
            states=("n_states", "sum"),
        )
        .reset_index()
    )
    stats["recall_pct"] = 100 * stats.pop("recall")
    yield "30", stats
    policy = read("gas_policy_by_seed")
    policy["ms"] = 1000 * policy.seconds_per_trajectory
    yield "31", summarize(policy, ["budget", "policy"], ["accuracy", "ms"])


def cost_tables(read):
    hard = read("nonuniform_cost_by_seed")
    yield (
        "32",
        summarize(
            hard, ["benchmark", "method"], ["accuracy", "avg_cost", "avg_queries"]
        ),
    )
    yield (
        "32_pairs",
        paired(
            hard, ["benchmark"], ["accuracy"], "forward_phi_cost", "greedy_voi_per_cost"
        ),
    )
    soft = read("stopping_by_seed")
    soft["cost_bits"] = soft.avg_queries * soft.cost_threshold
    metrics = ["accuracy", "avg_queries", "net_log_utility_bits"]
    yield (
        "33",
        summarize(
            soft, ["benchmark", "cost_threshold", "method"], metrics + ["cost_bits"]
        ),
    )
    yield (
        "34",
        paired(
            soft, ["benchmark", "cost_threshold"], metrics, "forward_phi", "greedy_voi"
        ),
    )


def generate(source, output):
    def read(name):
        return pd.read_csv(source / (name + ".csv"))

    output.mkdir(parents=True, exist_ok=True)
    for group in (cube_tables, mechanism_tables, learned_tables, cost_tables):
        for number, result in group(read):
            result.to_csv(
                output / f"table_{number}.csv", index=False, float_format="%.10g"
            )
            if number == "04":
                print(
                    result[
                        ["benchmark", "forward_saci_phi", "greedy_voi", "synergy_bits"]
                    ]
                    .round(5)
                    .to_string(index=False)
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=HERE / "records")
    parser.add_argument("--output", type=Path, default=HERE / "outputs" / "tables")
    args = parser.parse_args()
    print("Recomputing table statistics from recorded runs.")
    generate(args.records, args.output)
    print("CSV tables:", args.output)
