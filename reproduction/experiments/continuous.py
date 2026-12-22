"""Run acquisition with learned continuous conditional models."""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from saci.agents.continuous_forward_shapley import (  # noqa: E402
    ContinuousForwardShapleyAgent,
    ContinuousGreedyVOIAgent,
)
from saci.envs.continuous_gmm import (  # noqa: E402
    ClassConditionalGMM,
    KNNConditionalModel,
)


@dataclass(frozen=True)
class ContinuousSplit:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_validation: np.ndarray
    y_validation: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    source: str
    protocol: str
    metric: str = "accuracy"


def load_sefa_bank_marketing() -> ContinuousSplit:
    path = REPO / "data" / "uci" / "bank_marketing" / "bank" / ("bank-full.csv")
    frame = pd.read_csv(path, delimiter=";")
    y = (frame["y"] == "yes").astype(int).to_numpy()

    month_mapping = {
        "jan": 0,
        "feb": 31,
        "mar": 60,
        "apr": 91,
        "may": 121,
        "jun": 152,
        "jul": 182,
        "aug": 213,
        "sep": 244,
        "oct": 274,
        "nov": 305,
        "dec": 335,
    }
    continuous = np.stack(
        [
            frame["age"].to_numpy(),
            frame["balance"].to_numpy(),
            frame["duration"].to_numpy(),
            frame["campaign"].to_numpy(),
            frame["previous"].to_numpy(),
            np.asarray(
                [
                    month_mapping[month] + day
                    for month, day in zip(frame["month"], frame["day"])
                ]
            ),
            np.where(frame["pdays"].to_numpy() == -1, -500, frame["pdays"]),
        ],
        axis=1,
    ).astype(float)
    categorical_columns = [
        "job",
        "marital",
        "education",
        "default",
        "housing",
        "loan",
        "contact",
        "poutcome",
    ]
    category_mappings = {
        "job": {
            "management": 0,
            "technician": 1,
            "entrepreneur": 2,
            "blue-collar": 3,
            "retired": 4,
            "admin.": 5,
            "services": 6,
            "self-employed": 7,
            "unemployed": 8,
            "housemaid": 9,
            "student": 10,
            "unknown": -1,
        },
        "marital": {"single": 0, "married": 1, "divorced": 2},
        "education": {
            "primary": 0,
            "secondary": 1,
            "tertiary": 2,
            "unknown": -1,
        },
        "default": {"no": 0, "yes": 1},
        "housing": {"no": 0, "yes": 1},
        "loan": {"no": 0, "yes": 1},
        "contact": {"cellular": 0, "telephone": 1, "unknown": -1},
        "poutcome": {
            "failure": 0,
            "success": 1,
            "unknown": 2,
            "other": -1,
        },
    }
    categorical = np.stack(
        [
            frame[name].map(category_mappings[name]).to_numpy()
            for name in categorical_columns
        ],
        axis=1,
    ).astype(float)
    X = np.concatenate([continuous, categorical], axis=1)

    rng = np.random.default_rng(9675)
    indices = rng.permutation(len(X))
    train_end = int(0.8 * len(indices))
    validation_end = int(0.9 * len(indices))
    train_idx = indices[:train_end]
    validation_idx = indices[train_end:validation_end]
    test_idx = indices[validation_end:]
    names = [
        "age",
        "balance",
        "duration",
        "campaign",
        "previous",
        "date",
        "pdays",
        *categorical_columns,
    ]
    return ContinuousSplit(
        name="sefa_bank_marketing",
        X_train=X[train_idx],
        y_train=y[train_idx],
        X_validation=X[validation_idx],
        y_validation=y[validation_idx],
        X_test=X[test_idx],
        y_test=y[test_idx],
        feature_names=names,
        source="SEFA (ICML 2025), UCI Bank Marketing",
        protocol=(
            "SEFA feature set and seed 9675; 80/10/10 split; binary purchase target"
        ),
        metric="auroc",
    )


def load_uci_cardiotocography() -> ContinuousSplit:
    path = REPO / "data" / "uci" / "cardiotocography" / "CTG.xls"
    frame = pd.read_excel(path, sheet_name="Raw Data")
    frame = frame.dropna(how="all").reset_index(drop=True)
    frame.columns = [
        str(column).strip().lower().replace(" ", "_") for column in frame.columns
    ]
    target = "nsp"
    drop_columns = {
        "filename",
        "date",
        "segfile",
        "class",
        "a",
        "b",
        "c",
        "d",
        "e",
        "ad",
        "de",
        "ld",
        "fs",
        "susp",
    }
    frame = frame.dropna(subset=[target]).reset_index(drop=True)
    feature_names = [
        name for name in frame.columns if name not in drop_columns | {target}
    ]
    X = frame[feature_names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(X).all(axis=1)
    X = X[valid]
    y = frame.loc[valid, target].astype(int).to_numpy() - 1
    (
        X_train,
        X_heldout,
        y_train,
        y_heldout,
    ) = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=2026,
        stratify=y,
    )
    (
        X_validation,
        X_test,
        y_validation,
        y_test,
    ) = train_test_split(
        X_heldout,
        y_heldout,
        test_size=0.50,
        random_state=2026,
        stratify=y_heldout,
    )
    return ContinuousSplit(
        name="uci_cardiotocography",
        X_train=X_train,
        y_train=y_train,
        X_validation=X_validation,
        y_validation=y_validation,
        X_test=X_test,
        y_test=y_test,
        feature_names=feature_names,
        source="UCI Cardiotocography",
        protocol=(
            "23 numeric features; 3-class NSP target; stratified "
            "70/15/15 split with seed 2026"
        ),
    )


LOADERS = {"ctg": load_uci_cardiotocography, "bank": load_sefa_bank_marketing}


def parse_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_int_csv(value: str) -> list[int]:
    return [int(part) for part in parse_csv(value)]


def t_ci95(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    critical = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(len(values), 1.96)
    return float(critical * np.std(values, ddof=1) / math.sqrt(len(values)))


def evaluate_method(
    *,
    model,
    split: ContinuousSplit,
    method: str,
    budget: int,
    n_trials: int,
    value_samples: int,
    max_completion_sets: int,
    shapley_samples: int,
    seed: int,
) -> tuple[float, float, float, list[int], list[float]]:
    X_test = model.standardize(split.X_test)
    rng = np.random.default_rng(seed)
    if split.metric == "auroc":
        labels = np.unique(split.y_test)
        per_label = n_trials // len(labels)
        remainder = n_trials % len(labels)
        sampled = []
        for position, label in enumerate(labels):
            candidates = np.flatnonzero(split.y_test == label)
            count = per_label + int(position < remainder)
            sampled.extend(
                rng.choice(
                    candidates,
                    size=count,
                    replace=count > len(candidates),
                ).tolist()
            )
        picks = np.asarray(sampled, dtype=int)
        rng.shuffle(picks)
    else:
        picks = rng.choice(
            len(X_test),
            size=n_trials,
            replace=n_trials > len(X_test),
        )
    correct = 0
    query_counts = 0
    per_case = []
    positive_scores = []
    gold_labels = []
    for trial, idx in enumerate(picks):
        if method == "greedy_voi":
            agent = ContinuousGreedyVOIAgent(
                model,
                budget,
                seed=seed + 10_000 * trial,
                value_samples=value_samples,
            )
        else:
            variant = method.removeprefix("forward_phi_")
            agent = ContinuousForwardShapleyAgent(
                model,
                budget,
                seed=seed + 10_000 * trial,
                value_samples=value_samples,
                score_variant=variant,
                max_completion_sets=max_completion_sets,
                shapley_samples=shapley_samples,
            )
        state = {
            name: float(value)
            for name, value in zip(split.feature_names, X_test[int(idx)])
        }
        state[model.target] = int(split.y_test[int(idx)])
        episode = agent.run_episode(state)
        outcome = int(episode["correct"])
        correct += outcome
        query_counts += int(episode["n_queries"])
        per_case.append(outcome)
        gold_labels.append(int(episode["gold"]))
        positive_scores.append(float(episode["posterior"][1]))
    accuracy = correct / n_trials
    task_score = (
        float(roc_auc_score(gold_labels, positive_scores))
        if split.metric == "auroc" and len(set(gold_labels)) == 2
        else accuracy
    )
    return (
        accuracy,
        task_score,
        query_counts / n_trials,
        per_case,
        positive_scores,
    )


def accuracy_ceilings(
    model,
    split: ContinuousSplit,
) -> tuple[float, float, float]:
    X_test = model.standardize(split.X_test)
    prior_prediction = int(np.argmax(model.posterior({})))
    prior_accuracy = float(np.mean(split.y_test == prior_prediction))
    predictions = []
    positive_scores = []
    for row in X_test:
        observations = {
            name: float(value) for name, value in zip(split.feature_names, row)
        }
        posterior = model.posterior(observations)
        predictions.append(int(np.argmax(posterior)))
        positive_scores.append(float(posterior[1]))
    full_accuracy = float(np.mean(np.asarray(predictions) == split.y_test))
    full_task_score = (
        float(roc_auc_score(split.y_test, positive_scores))
        if split.metric == "auroc"
        else full_accuracy
    )
    return prior_accuracy, full_accuracy, full_task_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="ctg,bank")
    parser.add_argument(
        "--methods",
        default="forward_phi_residual,forward_phi_raw,greedy_voi",
    )
    parser.add_argument("--budgets", default="3")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--eval-trials", type=int, default=100)
    parser.add_argument("--value-samples", type=int, default=64)
    parser.add_argument("--max-completion-sets", type=int, default=0)
    parser.add_argument("--shapley-samples", type=int, default=0)
    parser.add_argument("--components", default="1,2,3,5")
    parser.add_argument("--reg-covar", type=float, default=1e-4)
    parser.add_argument("--max-fit-rows", type=int, default=60000)
    parser.add_argument(
        "--model",
        choices=["gmm", "knn"],
        default="knn",
    )
    parser.add_argument("--posterior-neighbors", type=int, default=25)
    parser.add_argument("--density-neighbors", type=int, default=25)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO / "results/saci_phi/continuous_literature",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "continuous_literature_raw.csv"
    summary_path = args.output_dir / "continuous_literature_summary.csv"
    paired_path = args.output_dir / "continuous_literature_paired.csv"
    selection_path = args.output_dir / "continuous_literature_gmm_selection.csv"
    rows = []
    selection_rows = []

    for dataset_name in parse_csv(args.datasets):
        split = LOADERS[dataset_name]()
        print(
            f"\n=== {split.name}: train={len(split.X_train)} "
            f"validation={len(split.X_validation)} test={len(split.X_test)} "
            f"features={split.X_train.shape[1]} ===",
            flush=True,
        )
        for seed in range(args.seeds):
            fit_start = time.perf_counter()
            if args.model == "gmm":
                model = ClassConditionalGMM.fit(
                    split.X_train,
                    split.y_train,
                    X_validation=split.X_validation,
                    y_validation=split.y_validation,
                    feature_names=split.feature_names,
                    component_candidates=parse_int_csv(args.components),
                    reg_covar=args.reg_covar,
                    seed=seed,
                    max_fit_rows=args.max_fit_rows,
                )
                selected_components = model.selected_components
            else:
                model = KNNConditionalModel.fit(
                    split.X_train,
                    split.y_train,
                    feature_names=split.feature_names,
                    posterior_neighbors=args.posterior_neighbors,
                    density_neighbors=args.density_neighbors,
                    seed=seed,
                    max_fit_rows=args.max_fit_rows,
                )
                selected_components = 0
            fit_seconds = time.perf_counter() - fit_start
            (
                prior_accuracy,
                full_accuracy,
                full_task_score,
            ) = accuracy_ceilings(model, split)
            print(
                f"seed={seed} model={args.model} "
                f"components={selected_components} "
                f"prior={prior_accuracy:.3f} full={full_accuracy:.3f} "
                f"full_{split.metric}={full_task_score:.3f} "
                f"fit={fit_seconds:.1f}s",
                flush=True,
            )
            if args.model == "gmm":
                for selection in model.selection_rows:
                    selection_rows.append(
                        {
                            "dataset": split.name,
                            "seed": seed,
                            "n_components": selection.n_components,
                            "train_bic": selection.train_bic,
                            "validation_log_likelihood": (
                                selection.validation_log_likelihood
                            ),
                            "selected": int(
                                selection.n_components == model.selected_components
                            ),
                        }
                    )
                pd.DataFrame(selection_rows).to_csv(selection_path, index=False)

            for budget in parse_int_csv(args.budgets):
                for method in parse_csv(args.methods):
                    started = time.perf_counter()
                    (
                        accuracy,
                        task_score,
                        average_queries,
                        per_case,
                        positive_scores,
                    ) = evaluate_method(
                        model=model,
                        split=split,
                        method=method,
                        budget=budget,
                        n_trials=args.eval_trials,
                        value_samples=args.value_samples,
                        max_completion_sets=args.max_completion_sets,
                        shapley_samples=args.shapley_samples,
                        seed=1_000_000 * seed + 10_000 * budget + 17,
                    )
                    eval_seconds = time.perf_counter() - started
                    rows.append(
                        {
                            "dataset": split.name,
                            "seed": seed,
                            "budget": budget,
                            "method": method,
                            "accuracy": accuracy,
                            "task_metric": split.metric,
                            "task_score": task_score,
                            "average_queries": average_queries,
                            "fit_seconds": fit_seconds,
                            "eval_seconds": eval_seconds,
                            "milliseconds_per_trajectory": (
                                1000.0 * eval_seconds / args.eval_trials
                            ),
                            "selected_components": (selected_components),
                            "model": args.model,
                            "posterior_neighbors": (
                                args.posterior_neighbors if args.model == "knn" else 0
                            ),
                            "density_neighbors": (
                                args.density_neighbors if args.model == "knn" else 0
                            ),
                            "prior_accuracy": prior_accuracy,
                            "full_accuracy": full_accuracy,
                            "full_task_score": full_task_score,
                            "n_train": len(split.X_train),
                            "n_validation": len(split.X_validation),
                            "n_test": len(split.X_test),
                            "n_features": len(split.feature_names),
                            "value_samples": args.value_samples,
                            "max_completion_sets": (args.max_completion_sets),
                            "shapley_samples": args.shapley_samples,
                            "source": split.source,
                            "protocol": split.protocol,
                            "per_case_correct": ";".join(
                                str(value) for value in per_case
                            ),
                            "per_case_positive_score": ";".join(
                                f"{value:.12g}" for value in positive_scores
                            ),
                        }
                    )
                    pd.DataFrame(rows).to_csv(raw_path, index=False)
                    print(
                        f"  B={budget} {method:20s} "
                        f"acc={accuracy:.3f} "
                        f"{split.metric}={task_score:.3f} "
                        f"eval={eval_seconds:.1f}s",
                        flush=True,
                    )

    raw = pd.DataFrame(rows)
    summary_rows = []
    for keys, group in raw.groupby(["dataset", "budget", "method"]):
        values = group["accuracy"].astype(float).tolist()
        task_values = group["task_score"].astype(float).tolist()
        summary_rows.append(
            {
                "dataset": keys[0],
                "budget": keys[1],
                "method": keys[2],
                "accuracy_mean": float(np.mean(values)),
                "accuracy_ci95": t_ci95(values),
                "accuracy_n": len(values),
                "task_metric": str(group["task_metric"].iloc[0]),
                "task_score_mean": float(np.mean(task_values)),
                "task_score_ci95": t_ci95(task_values),
                "milliseconds_per_trajectory_mean": float(
                    group["milliseconds_per_trajectory"].mean()
                ),
                "selected_components": ",".join(
                    str(value) for value in group["selected_components"].tolist()
                ),
                "prior_accuracy": float(group["prior_accuracy"].mean()),
                "full_accuracy": float(group["full_accuracy"].mean()),
                "full_task_score": float(group["full_task_score"].mean()),
                "n_features": int(group["n_features"].iloc[0]),
            }
        )
    summary = pd.DataFrame(summary_rows)
    greedy = summary[summary["method"] == "greedy_voi"][
        ["dataset", "budget", "accuracy_mean", "task_score_mean"]
    ].rename(
        columns={
            "accuracy_mean": "greedy_accuracy",
            "task_score_mean": "greedy_task_score",
        }
    )
    summary = summary.merge(greedy, on=["dataset", "budget"], how="left")
    summary["delta_greedy"] = summary["accuracy_mean"] - summary["greedy_accuracy"]
    summary["task_delta_greedy"] = (
        summary["task_score_mean"] - summary["greedy_task_score"]
    )
    summary.to_csv(summary_path, index=False)
    paired_rows = []
    for keys, group in raw.groupby(["dataset", "budget", "seed"]):
        by_method = {
            row["method"]: np.asarray(
                [
                    int(value)
                    for value in row["per_case_correct"].split(";")
                    if value != ""
                ],
                dtype=float,
            )
            for _, row in group.iterrows()
        }
        greedy_correct = by_method.get("greedy_voi")
        if greedy_correct is None:
            continue
        for method, correct in by_method.items():
            if not method.startswith("forward_phi_"):
                continue
            if len(correct) != len(greedy_correct):
                raise ValueError("Paired correctness arrays have different lengths")
            differences = correct - greedy_correct
            paired_rows.append(
                {
                    "dataset": keys[0],
                    "budget": keys[1],
                    "seed": keys[2],
                    "method": method,
                    "paired_delta": float(np.mean(differences)),
                    "forward_only_correct": int(np.sum(differences == 1)),
                    "greedy_only_correct": int(np.sum(differences == -1)),
                    "paired_n": len(differences),
                }
            )
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(paired_path, index=False)
    if not paired.empty:
        paired_summary = paired.groupby(
            ["dataset", "budget", "method"], as_index=False
        ).agg(
            paired_delta_mean=("paired_delta", "mean"),
            paired_delta_std=("paired_delta", "std"),
            paired_seed_n=("paired_delta", "count"),
            forward_only_correct=("forward_only_correct", "sum"),
            greedy_only_correct=("greedy_only_correct", "sum"),
            paired_n=("paired_n", "sum"),
        )
        paired_summary["paired_delta_ci95"] = [
            t_ci95(
                paired.loc[
                    (paired["dataset"] == dataset)
                    & (paired["budget"] == budget)
                    & (paired["method"] == method),
                    "paired_delta",
                ]
                .astype(float)
                .tolist()
            )
            for dataset, budget, method in zip(
                paired_summary["dataset"],
                paired_summary["budget"],
                paired_summary["method"],
            )
        ]
        paired_summary.to_csv(
            args.output_dir / "continuous_literature_paired_summary.csv",
            index=False,
        )
    print("\n", summary.to_string(index=False), flush=True)
    print(f"\nSaved: {raw_path}", flush=True)
    print(f"Saved: {summary_path}", flush=True)
    print(f"Saved: {paired_path}", flush=True)
    print(f"Saved: {selection_path}", flush=True)


if __name__ == "__main__":
    main()
