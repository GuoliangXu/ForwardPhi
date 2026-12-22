"""CUBE-NM Forward-Phi with a fully train-estimated generative model."""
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
from sklearn.mixture import GaussianMixture

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from afabench.common.bundle import load_bundle  # noqa: E402
from afabench.common.saci_phi_methods import (  # noqa: E402
    SaciPhiCubeNMAFAMethod,
    _entropy_bits,
)


TRAIN_BUNDLE = REPO / "outputs/cube_nm/0/train.bundle"
VAL_BUNDLE = REPO / "outputs/cube_nm/0/val.bundle"
TEST_BUNDLE = REPO / "outputs/cube_nm/0/test.bundle"
CLASSIFIER_BUNDLE = (
    REPO
    / "outputs/masked_mlp_classifier.bundle"
)


def parse_int_csv(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def t_ci95(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    tcrit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(
        len(values), 1.96
    )
    tensor = torch.tensor(values, dtype=torch.float64)
    return float(tcrit * tensor.std(unbiased=True).item() / math.sqrt(len(values)))


def fit_class_conditional_gmm(
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    seed: int,
    component_candidates: list[int],
    reg_covar: float,
    selection_criterion: str = "train_bic",
    validation_features: torch.Tensor | None = None,
    validation_labels: torch.Tensor | None = None,
) -> dict:
    X = features.detach().cpu().numpy()
    y = labels.argmax(dim=-1).detach().cpu().numpy()
    n_classes = labels.shape[-1]
    bic_rows = []
    fitted_by_components = {}

    for n_components in component_candidates:
        models = []
        bic_total = 0.0
        aic_total = 0.0
        feasible = True
        for label in range(n_classes):
            X_label = X[y == label]
            if len(X_label) <= n_components:
                feasible = False
                break
            model = GaussianMixture(
                n_components=n_components,
                covariance_type="diag",
                reg_covar=reg_covar,
                n_init=2,
                max_iter=300,
                random_state=seed + 100 * label + n_components,
            )
            model.fit(X_label)
            bic_total += float(model.bic(X_label))
            aic_total += float(model.aic(X_label))
            models.append(model)
        if feasible:
            validation_accuracy = float("nan")
            validation_conditional_log_likelihood = float("nan")
            if (
                validation_features is not None
                and validation_labels is not None
            ):
                val_X = validation_features.detach().cpu().numpy()
                val_y = validation_labels.argmax(dim=-1).detach().cpu().numpy()
                class_log_scores = []
                for label, model in enumerate(models):
                    validation_conditional_log_likelihood = (
                        0.0
                        if math.isnan(validation_conditional_log_likelihood)
                        else validation_conditional_log_likelihood
                    )
                    validation_conditional_log_likelihood += float(
                        model.score_samples(val_X[val_y == label]).sum()
                    )
                    class_log_scores.append(
                        model.score_samples(val_X)
                        + math.log(
                            (float((y == label).sum()) + 1.0)
                            / (float(len(y)) + n_classes)
                        )
                    )
                validation_accuracy = float(
                    (
                        np.stack(class_log_scores, axis=1).argmax(axis=1)
                        == val_y
                    ).mean()
                )
            bic_rows.append(
                {
                    "n_components": n_components,
                    "bic_total": bic_total,
                    "aic_total": aic_total,
                    "validation_accuracy": validation_accuracy,
                    "validation_conditional_log_likelihood": (
                        validation_conditional_log_likelihood
                    ),
                }
            )
            fitted_by_components[n_components] = models

    if not bic_rows:
        raise ValueError("No feasible GMM component count.")
    if selection_criterion == "train_bic":
        selected = min(
            bic_rows,
            key=lambda row: row["bic_total"],
        )["n_components"]
    elif selection_criterion == "train_aic":
        selected = min(
            bic_rows,
            key=lambda row: row["aic_total"],
        )["n_components"]
    elif selection_criterion == "validation_accuracy":
        if validation_features is None or validation_labels is None:
            raise ValueError(
                "validation_accuracy selection requires validation data."
            )
        selected = max(
            bic_rows,
            key=lambda row: (
                row["validation_accuracy"],
                -row["bic_total"],
                -row["n_components"],
            ),
        )["n_components"]
    elif selection_criterion == "validation_log_likelihood":
        if validation_features is None or validation_labels is None:
            raise ValueError(
                "validation_log_likelihood selection requires validation data."
            )
        selected = max(
            bic_rows,
            key=lambda row: (
                row["validation_conditional_log_likelihood"],
                -row["bic_total"],
                -row["n_components"],
            ),
        )["n_components"]
    else:
        raise ValueError(
            "selection_criterion must be train_bic, train_aic, "
            "validation_accuracy, or validation_log_likelihood."
        )
    models = fitted_by_components[int(selected)]
    class_counts = torch.bincount(
        torch.as_tensor(y, dtype=torch.long),
        minlength=n_classes,
    ).double()
    class_priors = (class_counts + 1.0) / (class_counts.sum() + n_classes)

    state_weights = []
    state_means = []
    state_variances = []
    state_labels = []
    for label, model in enumerate(models):
        for component in range(int(selected)):
            state_weights.append(
                float(class_priors[label].item())
                * float(model.weights_[component])
            )
            state_means.append(model.means_[component])
            state_variances.append(model.covariances_[component])
            state_labels.append(label)

    weights = torch.tensor(state_weights, dtype=torch.float32)
    weights = weights / weights.sum()
    return {
        "selected_components": int(selected),
        "bic_rows": bic_rows,
        "state_log_priors": weights.clamp_min(1e-30).log(),
        "state_means": torch.from_numpy(
            np.asarray(state_means, dtype=np.float32)
        ),
        "state_variances": torch.from_numpy(
            np.asarray(state_variances, dtype=np.float32)
        ).clamp_min(reg_covar),
        "state_labels": torch.tensor(state_labels, dtype=torch.long),
        "n_classes": n_classes,
    }


class LearnedGMMCubeNMMethod(SaciPhiCubeNMAFAMethod):
    """Forward-Phi over a class-conditional diagonal GMM learned from train."""

    def __init__(self, *, learned: dict, **kwargs):
        super().__init__(**kwargs)
        self.state_log_priors = learned["state_log_priors"].clone()
        self.state_means = learned["state_means"].clone()
        self.state_variances = learned["state_variances"].clone()
        self.state_labels = learned["state_labels"].clone()
        self.learned_components = int(learned["selected_components"])
        self.learned_n_classes = int(learned["n_classes"])
        self._mc_score_cache.clear()
        self._mc_cache_manifest = {
            **self._mc_cache_manifest,
            "learned_model": "class_conditional_diag_gmm",
            "learned_components": self.learned_components,
        }

    def _state_log_posterior(
        self,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = masked_features.detach().cpu()
        mask = feature_mask.detach().cpu().float()
        means = self.state_means
        variances = self.state_variances
        ll = -0.5 * (
            torch.log(2.0 * math.pi * variances)[None, :, :]
            + (x[:, None, :] - means[None, :, :]).pow(2)
            / variances[None, :, :]
        )
        logp = self.state_log_priors[None, :] + (
            ll * mask[:, None, :]
        ).sum(dim=-1)
        return logp - torch.logsumexp(logp, dim=-1, keepdim=True)

    def _label_posterior(
        self,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
    ) -> torch.Tensor:
        state_probs = self._state_log_posterior(
            masked_features, feature_mask
        ).exp()
        labels = self.state_labels.view(1, -1).expand(
            state_probs.shape[0], -1
        )
        out = torch.zeros(
            state_probs.shape[0],
            self.learned_n_classes,
            dtype=torch.float32,
        )
        out.scatter_add_(1, labels, state_probs)
        return out.to(masked_features.device)

    def _label_entropy(
        self,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
    ) -> torch.Tensor:
        return _entropy_bits(
            self._label_posterior(masked_features, feature_mask)
        )

    def _mc_predictive_likelihood_tables(
        self,
        *,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
        candidates: list[int],
    ):
        base_logp = self._state_log_posterior(
            masked_features.view(1, -1),
            feature_mask.view(1, -1),
        )[0]
        base_probs = base_logp.exp()
        base_label_probs = torch.zeros(
            self.learned_n_classes, dtype=torch.float32
        )
        base_label_probs.scatter_add_(
            0, self.state_labels, base_probs
        )
        base_entropy = float(_entropy_bits(base_label_probs).item())
        n_samples = max(int(self.mc_value_samples), 1)
        latent_idx = torch.multinomial(
            base_probs,
            n_samples,
            replacement=True,
            generator=self._rng,
        )
        ll_tables = torch.zeros(
            (len(candidates), n_samples, len(base_probs)),
            dtype=torch.float32,
        )
        for action_pos, selection in enumerate(candidates):
            if selection == 0:
                dimensions = list(range(self.n_contexts))
            else:
                dimensions = [self.n_contexts + int(selection) - 1]
            sample_means = self.state_means[latent_idx][:, dimensions]
            sample_vars = self.state_variances[latent_idx][:, dimensions]
            values = (
                torch.randn(
                    (n_samples, len(dimensions)),
                    generator=self._rng,
                )
                * sample_vars.sqrt()
                + sample_means
            )
            state_means = self.state_means[:, dimensions]
            state_vars = self.state_variances[:, dimensions]
            ll = -0.5 * (
                torch.log(2.0 * math.pi * state_vars)[None, :, :]
                + (
                    values[:, None, :] - state_means[None, :, :]
                ).pow(2)
                / state_vars[None, :, :]
            )
            ll_tables[action_pos] = ll.sum(dim=-1)
        return (
            base_entropy,
            base_logp,
            ll_tables,
            {action: pos for pos, action in enumerate(candidates)},
        )

    def _labels_from_state_probs(self, state_probs: torch.Tensor):
        labels = self.state_labels.view(1, -1).expand(
            state_probs.shape[0], -1
        )
        out = torch.zeros(
            state_probs.shape[0],
            self.learned_n_classes,
            dtype=torch.float32,
        )
        out.scatter_add_(1, labels, state_probs)
        return out

    def _mc_selection_score_bundle(
        self,
        *,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
        selection_mask: torch.Tensor,
    ) -> torch.Tensor:
        key = self._state_cache_key(
            masked_features, feature_mask, selection_mask
        )
        cached = self._mc_score_cache.get(key)
        if cached is not None:
            return cached.to(self._device)

        n_selections = 1 + self.n_contexts * self.block_size
        bundle = torch.full(
            (4, n_selections),
            -float("inf"),
            dtype=torch.float32,
        )
        available = [
            int(idx)
            for idx in (~selection_mask.detach().cpu())
            .nonzero(as_tuple=False)
            .flatten()
            .tolist()
        ]
        if not available:
            self._mc_score_cache[key] = bundle
            return bundle.to(self._device)
        used = int(selection_mask.sum().item())
        remaining_after_action = max(
            int(self.hard_budget) - used - 1, 0
        )
        candidates = self._mc_candidate_pool(
            masked_features=masked_features.detach().cpu(),
            feature_mask=feature_mask.detach().cpu(),
            selection_mask=selection_mask.detach().cpu(),
            available=available,
        )
        base_entropy, base_logp, ll_tables, candidate_to_pos = (
            self._mc_predictive_likelihood_tables(
                masked_features=masked_features.detach().cpu(),
                feature_mask=feature_mask.detach().cpu(),
                candidates=candidates,
            )
        )
        utility_cache: dict[tuple[int, ...], float] = {(): 0.0}

        def utility(selections) -> float:
            coalition = tuple(
                sorted(
                    {
                        int(x)
                        for x in selections
                        if int(x) in candidate_to_pos
                    }
                )
            )
            if coalition not in utility_cache:
                positions = [
                    candidate_to_pos[action] for action in coalition
                ]
                logp = base_logp.view(1, -1)
                if positions:
                    logp = logp + ll_tables[positions].sum(dim=0)
                logp = logp - torch.logsumexp(
                    logp, dim=-1, keepdim=True
                )
                label_probs = self._labels_from_state_probs(logp.exp())
                utility_cache[coalition] = max(
                    base_entropy
                    - float(_entropy_bits(label_probs).mean().item()),
                    0.0,
                )
            return utility_cache[coalition]

        for action in candidates:
            singleton = utility((action,))
            marginal_sum = 0.0
            for _ in range(max(int(self.mc_coalitions), 1)):
                predecessor = self._sample_predecessor_coalition(
                    candidates=candidates,
                    action=action,
                    max_size=remaining_after_action,
                )
                marginal_sum += (
                    utility((*predecessor, action))
                    - utility(predecessor)
                )
            raw_phi = max(
                marginal_sum / max(int(self.mc_coalitions), 1), 0.0
            )
            residual = max(raw_phi - singleton, 0.0)
            acquisition = raw_phi
            bundle[0, action] = acquisition
            bundle[1, action] = residual
            bundle[2, action] = raw_phi
            bundle[3, action] = singleton
        self._mc_score_cache[key] = bundle.detach().cpu()
        return bundle.to(self._device)

    def singleton_selection_scores(
        self,
        *,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
        selection_mask: torch.Tensor,
    ) -> torch.Tensor:
        rows = []
        n_selections = 1 + self.n_contexts * self.block_size
        for row in range(masked_features.shape[0]):
            row_scores = torch.full(
                (n_selections,),
                -float("inf"),
                dtype=torch.float32,
            )
            available = [
                int(idx)
                for idx in (~selection_mask[row].detach().cpu())
                .nonzero(as_tuple=False)
                .flatten()
                .tolist()
            ]
            if available:
                candidates = self._mc_candidate_pool(
                    masked_features=masked_features[row].detach().cpu(),
                    feature_mask=feature_mask[row].detach().cpu(),
                    selection_mask=selection_mask[row].detach().cpu(),
                    available=available,
                )
                base_entropy, base_logp, ll_tables, candidate_to_pos = (
                    self._mc_predictive_likelihood_tables(
                        masked_features=masked_features[row].detach().cpu(),
                        feature_mask=feature_mask[row].detach().cpu(),
                        candidates=candidates,
                    )
                )
                for action in candidates:
                    logp = base_logp.view(1, -1) + ll_tables[
                        candidate_to_pos[action]
                    ]
                    logp = logp - torch.logsumexp(
                        logp,
                        dim=-1,
                        keepdim=True,
                    )
                    label_probs = self._labels_from_state_probs(logp.exp())
                    row_scores[action] = max(
                        base_entropy
                        - float(_entropy_bits(label_probs).mean().item()),
                        0.0,
                    )
            rows.append(row_scores)
        return torch.stack(rows).to(masked_features.device)


def reveal(feature_mask, selection_mask, action: int, n_contexts: int):
    if action == 0:
        feature_mask[:, :n_contexts] = True
    else:
        feature_mask[:, n_contexts + action - 1] = True
    selection_mask[:, action] = True


def evaluate(
    *,
    method,
    dataset,
    classifier,
    budget: int,
    n_examples: int,
    score_kind: str = "acquisition",
) -> tuple[dict, list[dict]]:
    exact_correct = 0
    external_correct = 0
    context_first = 0
    context_any = 0
    raw = []
    started = time.perf_counter()
    for idx in range(n_examples):
        features = dataset.features[idx : idx + 1].clone()
        label = int(dataset.labels[idx].argmax().item())
        feature_mask = torch.zeros_like(features, dtype=torch.bool)
        selection_mask = torch.zeros(
            1,
            1 + dataset.n_contexts * dataset.block_size,
            dtype=torch.bool,
        )
        actions = []
        for step in range(1, budget + 1):
            masked = torch.where(
                feature_mask, features, torch.zeros_like(features)
            )
            if score_kind == "singleton":
                scores = method.singleton_selection_scores(
                    masked_features=masked,
                    feature_mask=feature_mask,
                    selection_mask=selection_mask,
                )
            else:
                scores = method.selection_scores(
                    masked_features=masked,
                    feature_mask=feature_mask,
                    selection_mask=selection_mask,
                    score_kind=score_kind,
                )
            action = int(scores[0].argmax().item())
            actions.append(action)
            reveal(feature_mask, selection_mask, action, dataset.n_contexts)
            masked = torch.where(
                feature_mask, features, torch.zeros_like(features)
            )
            exact_pred = int(
                method._label_posterior(masked, feature_mask)
                .argmax(dim=-1)
                .item()
            )
            external_pred = int(
                classifier(
                    masked,
                    feature_mask,
                    feature_shape=torch.Size([features.shape[-1]]),
                )
                .argmax(dim=-1)
                .item()
            )
            raw.append(
                {
                    "example": idx,
                    "step": step,
                    "action": action,
                    "exact_correct": int(exact_pred == label),
                    "external_correct": int(external_pred == label),
                }
            )
        exact_correct += int(raw[-1]["exact_correct"])
        external_correct += int(raw[-1]["external_correct"])
        context_first += int(actions[0] == 0)
        context_any += int(0 in actions)
    elapsed = time.perf_counter() - started
    return {
        "exact_accuracy": exact_correct / n_examples,
        "external_accuracy": external_correct / n_examples,
        "context_first_rate": context_first / n_examples,
        "context_any_rate": context_any / n_examples,
        "eval_seconds": elapsed,
        "milliseconds_per_trajectory": 1000.0 * elapsed / n_examples,
    }, raw


def classifier_ceilings(*, method, dataset, classifier, n_examples: int) -> dict:
    features = dataset.features[:n_examples].clone()
    labels = dataset.labels[:n_examples].argmax(dim=-1)
    context_mask = torch.zeros_like(features, dtype=torch.bool)
    context_mask[:, : dataset.n_contexts] = True
    full_mask = torch.ones_like(features, dtype=torch.bool)

    def accuracies(mask: torch.Tensor) -> tuple[float, float]:
        masked = torch.where(mask, features, torch.zeros_like(features))
        learned_pred = method._label_posterior(masked, mask).argmax(dim=-1)
        external_pred = classifier(
            masked,
            mask,
            feature_shape=torch.Size([features.shape[-1]]),
        ).argmax(dim=-1)
        return (
            float((learned_pred == labels).float().mean().item()),
            float((external_pred == labels).float().mean().item()),
        )

    learned_context, external_context = accuracies(context_mask)
    learned_full, external_full = accuracies(full_mask)
    return {
        "learned_context_accuracy": learned_context,
        "external_context_accuracy": external_context,
        "learned_full_accuracy": learned_full,
        "external_full_accuracy": external_full,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--component-candidates", default="1,2,3,4,5,6")
    parser.add_argument(
        "--component-selection",
        choices=[
            "train_bic",
            "train_aic",
            "validation_accuracy",
            "validation_log_likelihood",
        ],
        default="train_bic",
    )
    parser.add_argument("--reg-covar", type=float, default=1e-3)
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
        default=REPO / "extra/output/forward_phi_fully_learned_gmm",
    )
    args = parser.parse_args()
    seeds = parse_int_csv(args.seeds)
    component_candidates = parse_int_csv(args.component_candidates)
    train_dataset, _ = load_bundle(TRAIN_BUNDLE)
    val_dataset, _ = load_bundle(VAL_BUNDLE)
    test_dataset, _ = load_bundle(TEST_BUNDLE)
    classifier, _ = load_bundle(
        CLASSIFIER_BUNDLE, device=torch.device("cpu")
    )
    n_examples = min(args.n_examples, len(test_dataset))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_seed = []
    raw_rows = []
    bic_rows = []

    for seed in seeds:
        fit_start = time.perf_counter()
        learned = fit_class_conditional_gmm(
            train_dataset.features,
            train_dataset.labels,
            seed=seed,
            component_candidates=component_candidates,
            reg_covar=args.reg_covar,
            selection_criterion=args.component_selection,
            validation_features=(
                val_dataset.features
                if args.component_selection.startswith("validation_")
                else None
            ),
            validation_labels=(
                val_dataset.labels
                if args.component_selection.startswith("validation_")
                else None
            ),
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
            "n_test": n_examples,
            **metrics,
            **ceilings,
        }
        per_seed.append(row)
        for raw_row in raw:
            raw_rows.append({"seed": seed, **raw_row})
        for bic_row in learned["bic_rows"]:
            bic_rows.append({"seed": seed, **bic_row})
        pd.DataFrame(per_seed).to_csv(
            args.output_dir / "fully_learned_gmm_per_seed.csv",
            index=False,
        )
        pd.DataFrame(raw_rows).to_csv(
            args.output_dir / "fully_learned_gmm_raw.csv",
            index=False,
        )
        print(json.dumps(row, sort_keys=True), flush=True)

    per_seed_df = pd.DataFrame(per_seed)
    summary = {
        "n_seeds": len(per_seed_df),
        "score_kind": args.score_kind,
        "component_selection": args.component_selection,
        "selected_components": ";".join(
            str(x) for x in per_seed_df["selected_components"]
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
        values = per_seed_df[metric].astype(float).tolist()
        summary[f"{metric}_mean"] = sum(values) / len(values)
        summary[f"{metric}_ci95"] = t_ci95(values)
    pd.DataFrame([summary]).to_csv(
        args.output_dir / "fully_learned_gmm_summary.csv",
        index=False,
    )
    pd.DataFrame(bic_rows).to_csv(
        args.output_dir / "fully_learned_gmm_bic.csv",
        index=False,
    )
    (args.output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "model": "class_conditional_diagonal_gmm",
                "component_selection": args.component_selection,
                "component_selection_criterion": args.component_selection,
                "score_kind": args.score_kind,
                "component_candidates": component_candidates,
                "reg_covar": args.reg_covar,
                "uses_validation_for_selection": (
                    args.component_selection.startswith("validation_")
                ),
                "uses_oracle_structure": False,
                "uses_oracle_parameters": False,
                "uses_official_grouped_context_action": True,
                "candidate_pool": "all 51 official actions",
                "seeds": seeds,
                "n_train": len(train_dataset),
                "n_validation": len(val_dataset),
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
