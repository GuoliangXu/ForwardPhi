"""Class-conditional Gaussian-mixture model for continuous AFA tasks.

The model is fitted from training data only and supports the two operations
needed by Forward-Phi:

1. P(y | observed feature values)
2. Sampling future feature values conditional on the same observations

Unlike the discrete TAN surrogate, a full-covariance mixture can preserve
dependencies among multiple continuous features.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors


def _as_2d_float(values: np.ndarray) -> np.ndarray:
    out = np.asarray(values, dtype=float)
    if out.ndim != 2:
        raise ValueError(f"Expected a 2D feature matrix, got shape {out.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError("Continuous GMM inputs must be finite")
    return out


@dataclass(frozen=True)
class GMMSelectionRow:
    n_components: int
    train_bic: float
    validation_log_likelihood: float


class ClassConditionalGMM:
    """Train-estimated class-conditional full-covariance GMM."""

    target = "d"

    def __init__(
        self,
        *,
        feature_names: list[str],
        class_priors: np.ndarray,
        state_weights: np.ndarray,
        state_means: np.ndarray,
        state_covariances: np.ndarray,
        state_labels: np.ndarray,
        standardize_mean: np.ndarray,
        standardize_scale: np.ndarray,
        selected_components: int,
        selection_rows: list[GMMSelectionRow],
        reg_covar: float,
    ):
        self.feature_names = list(feature_names)
        self.feature_index = {name: idx for idx, name in enumerate(self.feature_names)}
        self.observable = set(self.feature_names)
        self.class_priors = np.asarray(class_priors, dtype=float)
        self.state_weights = np.asarray(state_weights, dtype=float)
        self.state_means = _as_2d_float(state_means)
        self.state_covariances = np.asarray(state_covariances, dtype=float)
        self.state_labels = np.asarray(state_labels, dtype=int)
        self.standardize_mean = np.asarray(standardize_mean, dtype=float)
        self.standardize_scale = np.asarray(standardize_scale, dtype=float)
        self.selected_components = int(selected_components)
        self.selection_rows = list(selection_rows)
        self.reg_covar = float(reg_covar)
        self.K = int(len(self.class_priors))
        self._log_state_weights = np.log(np.maximum(self.state_weights, 1e-300))
        self._subset_factor_cache: dict[
            tuple[int, ...], tuple[np.ndarray, np.ndarray]
        ] = {}

    @classmethod
    def fit(
        cls,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        X_validation: np.ndarray | None = None,
        y_validation: np.ndarray | None = None,
        feature_names: Iterable[str] | None = None,
        component_candidates: Iterable[int] = (1, 2, 3, 5),
        covariance_type: str = "full",
        reg_covar: float = 1e-4,
        n_init: int = 2,
        max_iter: int = 300,
        seed: int = 0,
        max_fit_rows: int | None = None,
    ) -> "ClassConditionalGMM":
        if covariance_type != "full":
            raise ValueError("ClassConditionalGMM currently requires full covariance")

        X_train = _as_2d_float(X_train)
        y_train = np.asarray(y_train, dtype=int).reshape(-1)
        if len(X_train) != len(y_train):
            raise ValueError("X_train and y_train lengths differ")
        if X_validation is not None:
            X_validation = _as_2d_float(X_validation)
        if y_validation is not None:
            y_validation = np.asarray(y_validation, dtype=int).reshape(-1)
        if (X_validation is None) != (y_validation is None):
            raise ValueError("Validation features and labels must be provided together")

        names = (
            list(feature_names)
            if feature_names is not None
            else [f"x{idx:03d}" for idx in range(X_train.shape[1])]
        )
        if len(names) != X_train.shape[1] or len(set(names)) != len(names):
            raise ValueError("feature_names must be unique and match X_train")

        mean = X_train.mean(axis=0)
        scale = X_train.std(axis=0, ddof=0)
        scale = np.where(scale > 1e-8, scale, 1.0)
        X_fit_all = (X_train - mean) / scale
        X_val_std = None if X_validation is None else (X_validation - mean) / scale

        labels = np.unique(y_train)
        if not np.array_equal(labels, np.arange(len(labels))):
            raise ValueError("Labels must be consecutive integers starting at zero")
        n_classes = len(labels)

        rng = np.random.default_rng(seed)
        if max_fit_rows is not None and len(X_fit_all) > max_fit_rows:
            per_class = max(int(max_fit_rows) // n_classes, 1)
            fit_indices = []
            for label in labels:
                candidates = np.flatnonzero(y_train == label)
                take = min(per_class, len(candidates))
                fit_indices.extend(
                    rng.choice(candidates, size=take, replace=False).tolist()
                )
            fit_indices = np.asarray(sorted(fit_indices), dtype=int)
            X_fit = X_fit_all[fit_indices]
            y_fit = y_train[fit_indices]
        else:
            X_fit = X_fit_all
            y_fit = y_train

        candidate_rows: list[GMMSelectionRow] = []
        fitted: dict[int, list[GaussianMixture]] = {}
        for n_components in sorted({int(x) for x in component_candidates}):
            if n_components <= 0:
                continue
            models: list[GaussianMixture] = []
            train_bic = 0.0
            validation_ll = 0.0
            feasible = True
            for label in labels:
                X_label = X_fit[y_fit == label]
                if len(X_label) <= n_components:
                    feasible = False
                    break
                model = GaussianMixture(
                    n_components=n_components,
                    covariance_type="full",
                    reg_covar=reg_covar,
                    n_init=n_init,
                    max_iter=max_iter,
                    random_state=seed + 1000 * int(label) + n_components,
                )
                model.fit(X_label)
                train_bic += float(model.bic(X_label))
                if X_val_std is not None and y_validation is not None:
                    X_val_label = X_val_std[y_validation == label]
                    if len(X_val_label):
                        validation_ll += float(model.score_samples(X_val_label).sum())
                models.append(model)
            if feasible:
                candidate_rows.append(
                    GMMSelectionRow(
                        n_components=n_components,
                        train_bic=train_bic,
                        validation_log_likelihood=validation_ll,
                    )
                )
                fitted[n_components] = models

        if not candidate_rows:
            raise ValueError("No feasible GMM component count")
        if X_val_std is not None:
            selected = max(
                candidate_rows,
                key=lambda row: (
                    row.validation_log_likelihood,
                    -row.train_bic,
                    -row.n_components,
                ),
            ).n_components
        else:
            selected = min(
                candidate_rows,
                key=lambda row: (row.train_bic, row.n_components),
            ).n_components

        class_counts = np.bincount(y_train, minlength=n_classes).astype(float)
        class_priors = (class_counts + 1.0) / (class_counts.sum() + n_classes)
        state_weights = []
        state_means = []
        state_covariances = []
        state_labels = []
        for label, model in enumerate(fitted[selected]):
            for component in range(selected):
                state_weights.append(class_priors[label] * model.weights_[component])
                state_means.append(model.means_[component])
                state_covariances.append(model.covariances_[component])
                state_labels.append(label)

        weights = np.asarray(state_weights, dtype=float)
        weights /= weights.sum()
        return cls(
            feature_names=names,
            class_priors=class_priors,
            state_weights=weights,
            state_means=np.asarray(state_means, dtype=float),
            state_covariances=np.asarray(state_covariances, dtype=float),
            state_labels=np.asarray(state_labels, dtype=int),
            standardize_mean=mean,
            standardize_scale=scale,
            selected_components=selected,
            selection_rows=candidate_rows,
            reg_covar=reg_covar,
        )

    def standardize(self, X: np.ndarray) -> np.ndarray:
        X = _as_2d_float(X)
        return (X - self.standardize_mean) / self.standardize_scale

    def _observation_arrays(
        self,
        observations: dict[str, float],
    ) -> tuple[tuple[int, ...], np.ndarray]:
        unknown = set(observations) - self.observable
        if unknown:
            raise KeyError(f"Unknown observed features: {sorted(unknown)}")
        indices = tuple(sorted(self.feature_index[name] for name in observations))
        inverse = {idx: name for name, idx in self.feature_index.items()}
        values = np.asarray(
            [observations[inverse[idx]] for idx in indices],
            dtype=float,
        )
        return indices, values

    def _subset_factors(
        self,
        indices: tuple[int, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        cached = self._subset_factor_cache.get(indices)
        if cached is not None:
            return cached
        if not indices:
            log_determinants = np.zeros(len(self.state_weights), dtype=float)
            inverses = np.zeros((len(self.state_weights), 0, 0), dtype=float)
        else:
            log_determinants = np.empty(len(self.state_weights), dtype=float)
            inverses = np.empty(
                (len(self.state_weights), len(indices), len(indices)),
                dtype=float,
            )
            for state, covariance in enumerate(self.state_covariances):
                sub = covariance[np.ix_(indices, indices)].copy()
                sub.flat[:: len(indices) + 1] += self.reg_covar
                sign, logdet = np.linalg.slogdet(sub)
                if sign <= 0:
                    raise np.linalg.LinAlgError(
                        "Observed covariance is not positive definite"
                    )
                log_determinants[state] = logdet
                inverses[state] = np.linalg.inv(sub)
        out = (log_determinants, inverses)
        self._subset_factor_cache[indices] = out
        return out

    def state_log_posterior(
        self,
        observations: dict[str, float],
    ) -> np.ndarray:
        indices, values = self._observation_arrays(observations)
        if not indices:
            return self._log_state_weights.copy()
        logdet, inverses = self._subset_factors(indices)
        means = self.state_means[:, indices]
        delta = values[None, :] - means
        quadratic = np.einsum("si,sij,sj->s", delta, inverses, delta, optimize=True)
        log_likelihood = -0.5 * (
            len(indices) * math.log(2.0 * math.pi) + logdet + quadratic
        )
        out = self._log_state_weights + log_likelihood
        return out - logsumexp(out)

    def posterior(self, observations: dict[str, float]) -> np.ndarray:
        state_probabilities = np.exp(self.state_log_posterior(observations))
        out = np.bincount(
            self.state_labels,
            weights=state_probabilities,
            minlength=self.K,
        ).astype(float)
        return out / max(float(out.sum()), 1e-300)

    def posterior_batch(
        self,
        observations: dict[str, float],
        variables: Iterable[str],
        samples: np.ndarray,
    ) -> np.ndarray:
        variables = tuple(variables)
        return np.stack(
            [
                self.posterior(
                    {
                        **observations,
                        **{
                            variable: float(value)
                            for variable, value in zip(variables, row)
                        },
                    }
                )
                for row in np.asarray(samples, dtype=float)
            ],
            axis=0,
        )

    def sample_features(
        self,
        observations: dict[str, float],
        variables: Iterable[str],
        *,
        n_samples: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        variables = tuple(variables)
        if not variables:
            return np.zeros((n_samples, 0), dtype=float)
        variable_indices = tuple(self.feature_index[name] for name in variables)
        observed_indices, observed_values = self._observation_arrays(observations)
        state_probs = np.exp(self.state_log_posterior(observations))
        states = rng.choice(
            len(state_probs),
            size=int(n_samples),
            replace=True,
            p=state_probs,
        )
        samples = np.empty((int(n_samples), len(variables)), dtype=float)

        for state in np.unique(states):
            row_mask = states == state
            mean_u = self.state_means[state, variable_indices]
            covariance = self.state_covariances[state]
            covariance_uu = covariance[
                np.ix_(variable_indices, variable_indices)
            ].copy()
            if observed_indices:
                covariance_oo = covariance[
                    np.ix_(observed_indices, observed_indices)
                ].copy()
                covariance_oo.flat[:: len(observed_indices) + 1] += self.reg_covar
                covariance_uo = covariance[np.ix_(variable_indices, observed_indices)]
                solved = np.linalg.solve(
                    covariance_oo,
                    observed_values - self.state_means[state, observed_indices],
                )
                conditional_mean = mean_u + covariance_uo @ solved
                conditional_covariance = covariance_uu - (
                    covariance_uo
                    @ np.linalg.solve(
                        covariance_oo,
                        covariance_uo.T,
                    )
                )
            else:
                conditional_mean = mean_u
                conditional_covariance = covariance_uu
            conditional_covariance = 0.5 * (
                conditional_covariance + conditional_covariance.T
            )
            conditional_covariance.flat[:: len(variable_indices) + 1] += self.reg_covar
            samples[row_mask] = rng.multivariate_normal(
                conditional_mean,
                conditional_covariance,
                size=int(row_mask.sum()),
                check_valid="ignore",
            )
        return samples


class KNNConditionalModel:
    """Nonparametric arbitrary-conditioning model used by ACO-style runs."""

    target = "d"

    def __init__(
        self,
        *,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: list[str],
        standardize_mean: np.ndarray,
        standardize_scale: np.ndarray,
        posterior_neighbors: int,
        density_neighbors: int,
        alpha: float,
    ):
        self.X_train = _as_2d_float(X_train)
        self.y_train = np.asarray(y_train, dtype=int).reshape(-1)
        self.feature_names = list(feature_names)
        self.feature_index = {
            name: index for index, name in enumerate(self.feature_names)
        }
        self.observable = set(self.feature_names)
        self.standardize_mean = np.asarray(standardize_mean, dtype=float)
        self.standardize_scale = np.asarray(standardize_scale, dtype=float)
        self.posterior_neighbors = int(posterior_neighbors)
        self.density_neighbors = int(density_neighbors)
        self.alpha = float(alpha)
        self.K = int(self.y_train.max()) + 1
        counts = np.bincount(self.y_train, minlength=self.K).astype(float)
        self.class_priors = (counts + self.alpha) / (counts.sum() + self.alpha * self.K)
        self._neighbor_models: dict[tuple[int, ...], NearestNeighbors] = {}

    @classmethod
    def fit(
        cls,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        feature_names: Iterable[str] | None = None,
        posterior_neighbors: int = 25,
        density_neighbors: int = 25,
        alpha: float = 0.5,
        max_fit_rows: int | None = None,
        seed: int = 0,
    ) -> "KNNConditionalModel":
        X_train = _as_2d_float(X_train)
        y_train = np.asarray(y_train, dtype=int).reshape(-1)
        names = (
            list(feature_names)
            if feature_names is not None
            else [f"x{idx:03d}" for idx in range(X_train.shape[1])]
        )
        mean = X_train.mean(axis=0)
        scale = X_train.std(axis=0, ddof=0)
        scale = np.where(scale > 1e-8, scale, 1.0)
        X_standardized = (X_train - mean) / scale

        if max_fit_rows is not None and len(X_train) > max_fit_rows:
            rng = np.random.default_rng(seed)
            labels = np.unique(y_train)
            per_class = max(int(max_fit_rows) // len(labels), 1)
            selected = []
            for label in labels:
                candidates = np.flatnonzero(y_train == label)
                take = min(per_class, len(candidates))
                selected.extend(
                    rng.choice(candidates, size=take, replace=False).tolist()
                )
            selected = np.asarray(sorted(selected), dtype=int)
            X_standardized = X_standardized[selected]
            y_train = y_train[selected]

        return cls(
            X_train=X_standardized,
            y_train=y_train,
            feature_names=names,
            standardize_mean=mean,
            standardize_scale=scale,
            posterior_neighbors=posterior_neighbors,
            density_neighbors=density_neighbors,
            alpha=alpha,
        )

    def standardize(self, X: np.ndarray) -> np.ndarray:
        X = _as_2d_float(X)
        return (X - self.standardize_mean) / self.standardize_scale

    def _observation_arrays(
        self,
        observations: dict[str, float],
    ) -> tuple[tuple[int, ...], np.ndarray]:
        unknown = set(observations) - self.observable
        if unknown:
            raise KeyError(f"Unknown observed features: {sorted(unknown)}")
        indices = tuple(sorted(self.feature_index[name] for name in observations))
        inverse = {idx: name for name, idx in self.feature_index.items()}
        values = np.asarray(
            [observations[inverse[idx]] for idx in indices],
            dtype=float,
        )
        return indices, values

    def _neighbor_model(
        self,
        indices: tuple[int, ...],
    ) -> NearestNeighbors:
        cached = self._neighbor_models.get(indices)
        if cached is not None:
            return cached
        # Dynamic acquisition creates many feature subsets that are queried
        # only a few times. Exact brute-force search avoids rebuilding a
        # separate KD-tree for every such subset.
        model = NearestNeighbors(algorithm="brute")
        model.fit(self.X_train[:, indices])
        self._neighbor_models[indices] = model
        return model

    def neighbor_indices(
        self,
        observations: dict[str, float],
        n_neighbors: int,
    ) -> np.ndarray:
        indices, values = self._observation_arrays(observations)
        if not indices:
            return np.arange(len(self.X_train), dtype=int)
        count = min(max(int(n_neighbors), 1), len(self.X_train))
        model = self._neighbor_model(indices)
        return model.kneighbors(
            values.reshape(1, -1),
            n_neighbors=count,
            return_distance=False,
        )[0]

    def posterior(self, observations: dict[str, float]) -> np.ndarray:
        if not observations:
            return self.class_priors.copy()
        indices = self.neighbor_indices(observations, self.posterior_neighbors)
        counts = np.bincount(self.y_train[indices], minlength=self.K).astype(float)
        counts += self.alpha
        return counts / counts.sum()

    def posterior_batch(
        self,
        observations: dict[str, float],
        variables: Iterable[str],
        samples: np.ndarray,
    ) -> np.ndarray:
        variables = tuple(variables)
        combined_names = tuple(sorted(set(observations) | set(variables)))
        combined_indices = tuple(self.feature_index[name] for name in combined_names)
        variable_position = {name: index for index, name in enumerate(variables)}
        samples = np.asarray(samples, dtype=float)
        queries = np.empty((len(samples), len(combined_names)), dtype=float)
        for column, name in enumerate(combined_names):
            if name in observations:
                queries[:, column] = float(observations[name])
            else:
                queries[:, column] = samples[:, variable_position[name]]
        count = min(
            max(int(self.posterior_neighbors), 1),
            len(self.X_train),
        )
        model = self._neighbor_model(combined_indices)
        neighbors = model.kneighbors(
            queries,
            n_neighbors=count,
            return_distance=False,
        )
        labels = self.y_train[neighbors]
        out = np.empty((len(samples), self.K), dtype=float)
        for label in range(self.K):
            out[:, label] = np.sum(labels == label, axis=1)
        out += self.alpha
        return out / out.sum(axis=1, keepdims=True)

    def sample_features(
        self,
        observations: dict[str, float],
        variables: Iterable[str],
        *,
        n_samples: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        variables = tuple(variables)
        if not variables:
            return np.zeros((n_samples, 0), dtype=float)
        if observations:
            candidates = self.neighbor_indices(observations, self.density_neighbors)
        else:
            candidates = np.arange(len(self.X_train), dtype=int)
        sampled = rng.choice(
            candidates,
            size=int(n_samples),
            replace=int(n_samples) > len(candidates),
        )
        variable_indices = [self.feature_index[name] for name in variables]
        return self.X_train[np.ix_(sampled, variable_indices)]
