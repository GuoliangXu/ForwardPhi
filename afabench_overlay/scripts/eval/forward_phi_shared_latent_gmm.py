"""CUBE-NM with a train-estimated shared-latent generative model.

The earlier class-conditional GMM learns separate mixture weights for each
label. With only 600 training cases this can turn chance context/label count
differences into artificial singleton signal. This model instead:

1. learns an unlabeled mixture z from training features;
2. uses the factorized prior p(z) p(y);
3. estimates diagonal p(x | z, y) with shrinkage.

No benchmark generator parameters or true context labels are used for fitting.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from afabench.common.bundle import load_bundle  # noqa: E402
from forward_phi_fully_learned_gmm import (  # noqa: E402
    CLASSIFIER_BUNDLE,
    TEST_BUNDLE,
    TRAIN_BUNDLE,
    VAL_BUNDLE,
    LearnedGMMCubeNMMethod,
    classifier_ceilings,
    evaluate,
    parse_int_csv,
    t_ci95,
)


def _state_label_posterior(
    X: np.ndarray,
    *,
    state_log_priors: np.ndarray,
    state_means: np.ndarray,
    state_variances: np.ndarray,
    state_labels: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    likelihood = -0.5 * (
        np.log(2.0 * math.pi * state_variances)[None, :, :]
        + (X[:, None, :] - state_means[None, :, :]) ** 2
        / state_variances[None, :, :]
    ).sum(axis=-1)
    state_logp = state_log_priors[None, :] + likelihood
    state_logp -= logsumexp(state_logp, axis=1, keepdims=True)
    state_probs = np.exp(state_logp)
    out = np.zeros((len(X), n_classes), dtype=float)
    for label in range(n_classes):
        out[:, label] = state_probs[:, state_labels == label].sum(axis=1)
    return out


def fit_shared_latent_gmm(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    validation_features: torch.Tensor,
    validation_labels: torch.Tensor,
    *,
    seed: int,
    component_candidates: list[int],
    n_contexts: int,
    context_label_independent: bool,
    reg_covar: float,
    shrinkage: float,
    selection_criterion: str,
    refit_with_validation: bool = True,
) -> dict:
    X = train_features.detach().cpu().numpy().astype(float)
    y = train_labels.argmax(dim=-1).detach().cpu().numpy().astype(int)
    X_val = validation_features.detach().cpu().numpy().astype(float)
    y_val = validation_labels.argmax(dim=-1).detach().cpu().numpy().astype(int)
    n_classes = train_labels.shape[-1]

    standardize_mean = X.mean(axis=0)
    standardize_scale = X.std(axis=0)
    standardize_scale = np.where(standardize_scale > 1e-8, standardize_scale, 1.0)
    X_standardized = (X - standardize_mean) / standardize_scale
    X_val_standardized = (X_val - standardize_mean) / standardize_scale

    class_counts = np.bincount(y, minlength=n_classes).astype(float)
    class_priors = (class_counts + 1.0) / (
        class_counts.sum() + n_classes
    )
    rows = []
    candidates = {}

    for n_components in component_candidates:
        mixture = GaussianMixture(
            n_components=n_components,
            covariance_type="diag",
            reg_covar=reg_covar,
            n_init=5,
            max_iter=500,
            random_state=seed + n_components,
        )
        mixture.fit(X_standardized)
        responsibilities = mixture.predict_proba(X_standardized)
        state_weights = []
        state_means = []
        state_variances = []
        state_labels = []

        for component in range(n_components):
            component_weight = responsibilities[:, component]
            component_mean = np.average(
                X, axis=0, weights=component_weight
            )
            component_variance = np.average(
                (X - component_mean) ** 2,
                axis=0,
                weights=component_weight,
            )
            component_variance = np.maximum(
                component_variance, reg_covar
            )
            for label in range(n_classes):
                weights = component_weight * (y == label)
                effective_count = float(weights.sum())
                if effective_count > 1e-8:
                    empirical_mean = np.average(X, axis=0, weights=weights)
                    empirical_variance = np.average(
                        (X - empirical_mean) ** 2,
                        axis=0,
                        weights=weights,
                    )
                else:
                    empirical_mean = component_mean
                    empirical_variance = component_variance
                denominator = effective_count + shrinkage
                mean = (
                    effective_count * empirical_mean
                    + shrinkage * component_mean
                ) / denominator
                second_moment = (
                    effective_count
                    * (empirical_variance + empirical_mean**2)
                    + shrinkage
                    * (component_variance + component_mean**2)
                ) / denominator
                variance = np.maximum(
                    second_moment - mean**2, reg_covar
                )
                if context_label_independent:
                    mean[:n_contexts] = component_mean[:n_contexts]
                    variance[:n_contexts] = component_variance[:n_contexts]
                state_weights.append(
                    float(mixture.weights_[component])
                    * float(class_priors[label])
                )
                state_means.append(mean)
                state_variances.append(variance)
                state_labels.append(label)

        state_weights = np.asarray(state_weights, dtype=float)
        state_weights /= state_weights.sum()
        state_means = np.asarray(state_means, dtype=float)
        state_variances = np.asarray(state_variances, dtype=float)
        state_labels = np.asarray(state_labels, dtype=int)
        posterior = _state_label_posterior(
            X_val,
            state_log_priors=np.log(np.maximum(state_weights, 1e-300)),
            state_means=state_means,
            state_variances=state_variances,
            state_labels=state_labels,
            n_classes=n_classes,
        )
        validation_accuracy = float(
            np.mean(posterior.argmax(axis=1) == y_val)
        )
        validation_label_log_likelihood = float(
            np.log(
                np.maximum(posterior[np.arange(len(y_val)), y_val], 1e-300)
            ).sum()
        )
        row = {
            "n_components": n_components,
            "train_bic": float(mixture.bic(X_standardized)),
            "train_aic": float(mixture.aic(X_standardized)),
            "validation_feature_log_likelihood": float(
                mixture.score_samples(X_val_standardized).sum()
            ),
            "validation_label_log_likelihood": (
                validation_label_log_likelihood
            ),
            "validation_accuracy": validation_accuracy,
        }
        rows.append(row)
        candidates[n_components] = {
            "state_log_priors": torch.tensor(
                np.log(np.maximum(state_weights, 1e-300)),
                dtype=torch.float32,
            ),
            "state_means": torch.tensor(
                state_means, dtype=torch.float32
            ),
            "state_variances": torch.tensor(
                state_variances, dtype=torch.float32
            ),
            "state_labels": torch.tensor(
                state_labels, dtype=torch.long
            ),
        }

    if selection_criterion == "validation_label_log_likelihood":
        selected = max(
            rows,
            key=lambda row: (
                row["validation_label_log_likelihood"],
                row["validation_accuracy"],
                -row["n_components"],
            ),
        )["n_components"]
    elif selection_criterion == "validation_accuracy":
        selected = max(
            rows,
            key=lambda row: (
                row["validation_accuracy"],
                row["validation_label_log_likelihood"],
                -row["n_components"],
            ),
        )["n_components"]
    elif selection_criterion == "validation_feature_log_likelihood":
        selected = max(
            rows,
            key=lambda row: (
                row["validation_feature_log_likelihood"],
                -row["n_components"],
            ),
        )["n_components"]
    else:
        raise ValueError(f"Unknown selection criterion: {selection_criterion}")

    if refit_with_validation:
        X_refit = np.concatenate([X, X_val], axis=0)
        y_refit = np.concatenate([y, y_val], axis=0)
        refit_mean = X_refit.mean(axis=0)
        refit_scale = X_refit.std(axis=0)
        refit_scale = np.where(refit_scale > 1e-8, refit_scale, 1.0)
        X_refit_standardized = (X_refit - refit_mean) / refit_scale
        mixture = GaussianMixture(
            n_components=int(selected),
            covariance_type="diag",
            reg_covar=reg_covar,
            n_init=5,
            max_iter=500,
            random_state=seed + int(selected),
        )
        mixture.fit(X_refit_standardized)
        responsibilities = mixture.predict_proba(X_refit_standardized)
        class_counts = np.bincount(
            y_refit, minlength=n_classes
        ).astype(float)
        class_priors = (class_counts + 1.0) / (
            class_counts.sum() + n_classes
        )
        state_weights = []
        state_means = []
        state_variances = []
        state_labels = []
        for component in range(int(selected)):
            component_weight = responsibilities[:, component]
            component_mean = np.average(
                X_refit, axis=0, weights=component_weight
            )
            component_variance = np.average(
                (X_refit - component_mean) ** 2,
                axis=0,
                weights=component_weight,
            )
            component_variance = np.maximum(
                component_variance, reg_covar
            )
            for label in range(n_classes):
                weights = component_weight * (y_refit == label)
                effective_count = float(weights.sum())
                if effective_count > 1e-8:
                    empirical_mean = np.average(
                        X_refit, axis=0, weights=weights
                    )
                    empirical_variance = np.average(
                        (X_refit - empirical_mean) ** 2,
                        axis=0,
                        weights=weights,
                    )
                else:
                    empirical_mean = component_mean
                    empirical_variance = component_variance
                denominator = effective_count + shrinkage
                mean = (
                    effective_count * empirical_mean
                    + shrinkage * component_mean
                ) / denominator
                second_moment = (
                    effective_count
                    * (empirical_variance + empirical_mean**2)
                    + shrinkage
                    * (component_variance + component_mean**2)
                ) / denominator
                variance = np.maximum(
                    second_moment - mean**2, reg_covar
                )
                if context_label_independent:
                    mean[:n_contexts] = component_mean[:n_contexts]
                    variance[:n_contexts] = component_variance[:n_contexts]
                state_weights.append(
                    float(mixture.weights_[component])
                    * float(class_priors[label])
                )
                state_means.append(mean)
                state_variances.append(variance)
                state_labels.append(label)
        state_weights = np.asarray(state_weights, dtype=float)
        state_weights /= state_weights.sum()
        candidates[int(selected)] = {
            "state_log_priors": torch.tensor(
                np.log(np.maximum(state_weights, 1e-300)),
                dtype=torch.float32,
            ),
            "state_means": torch.tensor(
                np.asarray(state_means), dtype=torch.float32
            ),
            "state_variances": torch.tensor(
                np.asarray(state_variances), dtype=torch.float32
            ),
            "state_labels": torch.tensor(
                np.asarray(state_labels), dtype=torch.long
            ),
        }

    return {
        "selected_components": int(selected),
        "bic_rows": rows,
        "n_classes": n_classes,
        **candidates[int(selected)],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--component-candidates", default="2,3,4,5,6,7,8")
    parser.add_argument(
        "--component-selection",
        choices=[
            "validation_label_log_likelihood",
            "validation_accuracy",
            "validation_feature_log_likelihood",
        ],
        default="validation_label_log_likelihood",
    )
    parser.add_argument("--reg-covar", type=float, default=1e-3)
    parser.add_argument("--shrinkage", type=float, default=5.0)
    parser.add_argument(
        "--context-emission",
        choices=["independent", "label_dependent"],
        default="independent",
    )
    parser.add_argument("--budget", type=int, default=5)
    parser.add_argument("--mc-coalitions", type=int, default=16)
    parser.add_argument("--mc-value-samples", type=int, default=128)
    parser.add_argument("--n-examples", type=int, default=200)
    parser.add_argument(
        "--score-kind",
        choices=["acquisition", "singleton"],
        default="acquisition",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO / "extra/output/forward_phi_shared_latent_gmm",
    )
    args = parser.parse_args()

    seeds = parse_int_csv(args.seeds)
    component_candidates = parse_int_csv(args.component_candidates)
    train_dataset, _ = load_bundle(TRAIN_BUNDLE)
    validation_dataset, _ = load_bundle(VAL_BUNDLE)
    test_dataset, _ = load_bundle(TEST_BUNDLE)
    classifier, _ = load_bundle(
        CLASSIFIER_BUNDLE, device=torch.device("cpu")
    )
    n_examples = min(args.n_examples, len(test_dataset))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_seed = []
    raw_rows = []
    selection_rows = []

    for seed in seeds:
        fit_start = time.perf_counter()
        learned = fit_shared_latent_gmm(
            train_dataset.features,
            train_dataset.labels,
            validation_dataset.features,
            validation_dataset.labels,
            seed=seed,
            component_candidates=component_candidates,
            n_contexts=int(test_dataset.n_contexts),
            context_label_independent=(
                args.context_emission == "independent"
            ),
            reg_covar=args.reg_covar,
            shrinkage=args.shrinkage,
            selection_criterion=args.component_selection,
        )
        fit_seconds = time.perf_counter() - fit_start
        method = LearnedGMMCubeNMMethod(
            learned=learned,
            n_contexts=int(test_dataset.n_contexts),
            n_classes=int(test_dataset.label_shape.numel()),
            block_size=int(test_dataset.block_size),
            hard_budget=args.budget,
            score_variant="mc_shapley_raw",
            mc_coalitions=args.mc_coalitions,
            mc_value_samples=args.mc_value_samples,
            mc_seed=seed,
            mc_candidate_pool_size=51,
            mc_force_context_in_pool=False,
            mc_candidate_pool_strategy="one_step",
        )
        metrics, raw = evaluate(
            method=method,
            dataset=test_dataset,
            classifier=classifier,
            budget=args.budget,
            n_examples=n_examples,
            score_kind=args.score_kind,
        )
        ceilings = classifier_ceilings(
            method=method,
            dataset=test_dataset,
            classifier=classifier,
            n_examples=n_examples,
        )
        row = {
            "seed": seed,
            "score_kind": args.score_kind,
            "selected_components": learned["selected_components"],
            "fit_seconds": fit_seconds,
            "n_train": len(train_dataset),
            "n_validation": len(validation_dataset),
            "n_test": n_examples,
            **metrics,
            **ceilings,
        }
        per_seed.append(row)
        raw_rows.extend({"seed": seed, **item} for item in raw)
        selection_rows.extend(
            {"seed": seed, **item} for item in learned["bic_rows"]
        )
        pd.DataFrame(per_seed).to_csv(
            args.output_dir / "shared_latent_per_seed.csv", index=False
        )
        pd.DataFrame(raw_rows).to_csv(
            args.output_dir / "shared_latent_raw.csv", index=False
        )
        pd.DataFrame(selection_rows).to_csv(
            args.output_dir / "shared_latent_selection.csv", index=False
        )
        print(json.dumps(row, sort_keys=True), flush=True)

    frame = pd.DataFrame(per_seed)
    summary = {
        "n_seeds": len(frame),
        "score_kind": args.score_kind,
        "component_selection": args.component_selection,
        "selected_components": ";".join(
            str(value) for value in frame["selected_components"]
        ),
    }
    for metric in [
        "exact_accuracy",
        "external_accuracy",
        "context_first_rate",
        "context_any_rate",
        "learned_context_accuracy",
        "external_context_accuracy",
        "learned_full_accuracy",
        "external_full_accuracy",
        "fit_seconds",
        "milliseconds_per_trajectory",
    ]:
        values = frame[metric].astype(float).tolist()
        summary[f"{metric}_mean"] = float(np.mean(values))
        summary[f"{metric}_ci95"] = t_ci95(values)
    pd.DataFrame([summary]).to_csv(
        args.output_dir / "shared_latent_summary.csv", index=False
    )
    (args.output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "model": "shared_latent_diagonal_gmm",
                "fit": "unlabeled mixture plus shrunk p(x|z,y)",
                "prior": "factorized p(z)p(y)",
                "uses_oracle_structure": False,
                "uses_oracle_parameters": False,
                "uses_true_context_labels": False,
                "context_emission": args.context_emission,
                "uses_official_grouped_context_action": True,
                "candidate_pool": "all 51 official actions",
                "component_selection": args.component_selection,
                "component_candidates": component_candidates,
                "shrinkage": args.shrinkage,
                "seeds": seeds,
                "n_train": len(train_dataset),
                "n_validation": len(validation_dataset),
                "refit_with_validation": True,
                "n_test": n_examples,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(pd.DataFrame([summary]).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
