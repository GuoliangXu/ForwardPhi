"""Fit CUBE-NM generator parameters on the training split and evaluate the proxy shortlist."""
from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

import torch

# afabench is installed in editable mode in the repo
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from afabench.common.saci_phi_methods import SaciPhiCubeNMAFAMethod  # noqa: E402
from afabench.common.bundle import load_bundle  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TRAIN_BUNDLE = REPO / "outputs/cube_nm/0/train.bundle"
TEST_BUNDLE = REPO / "outputs/cube_nm/0/test.bundle"


def fit_mle_parameters(train_features: torch.Tensor, train_labels: torch.Tensor,
                       n_contexts: int = 5, block_size: int = 10,
                       n_classes: int = 8) -> dict:
    """Estimate generative-model parameters from training data via MLE."""
    N, F = train_features.shape
    labels = train_labels.argmax(-1)  # (N,)

    # Identify each sample's context from its noisy one-hot encoding
    context_features = train_features[:, :n_contexts]
    contexts = context_features.argmax(-1)  # (N,)

    # Fit context_feature_std: residual after subtracting the one-hot pattern
    ctx_onehot = torch.nn.functional.one_hot(contexts, n_contexts).float()
    ctx_residuals = context_features - ctx_onehot
    context_feature_std = float(ctx_residuals.std(unbiased=False).item())

    # Fit empirical (context, label, position) means for informative blocks
    # Block features live at indices [n_contexts + ctx*block_size + position]
    empirical_means = torch.zeros(n_contexts, n_classes, block_size)
    empirical_counts = torch.zeros(n_contexts, n_classes, dtype=torch.long)
    for ctx_id in range(n_contexts):
        for lbl in range(n_classes):
            mask = (contexts == ctx_id) & (labels == lbl)
            empirical_counts[ctx_id, lbl] = int(mask.sum().item())
            if int(mask.sum().item()) < 1:
                continue
            for pos in range(block_size):
                feat_idx = n_contexts + ctx_id * block_size + pos
                empirical_means[ctx_id, lbl, pos] = train_features[mask, feat_idx].mean()

    # Fit informative_feature_std: pooled residual std around empirical means
    informative_residuals = []
    for ctx_id in range(n_contexts):
        for lbl in range(n_classes):
            mask = (contexts == ctx_id) & (labels == lbl)
            if int(mask.sum().item()) < 2:
                continue
            for pos in range(block_size):
                feat_idx = n_contexts + ctx_id * block_size + pos
                vals = train_features[mask, feat_idx]
                informative_residuals.append(vals - empirical_means[ctx_id, lbl, pos])
    if informative_residuals:
        informative_residuals = torch.cat(informative_residuals)
        informative_feature_std = float(informative_residuals.std(unbiased=False).item())
    else:
        informative_feature_std = 0.3

    # Fit non-informative parameters: features in non-active blocks
    non_inf_values = []
    for ctx_id in range(n_contexts):
        mask = contexts == ctx_id
        for block in range(n_contexts):
            if block == ctx_id:
                continue  # active block, skip
            for pos in range(block_size):
                feat_idx = n_contexts + block * block_size + pos
                non_inf_values.append(train_features[mask, feat_idx])
    non_inf_values = torch.cat(non_inf_values)
    non_informative_feature_mean = float(non_inf_values.mean().item())
    non_informative_feature_std = float(non_inf_values.std(unbiased=False).item())

    return {
        "context_feature_std": context_feature_std,
        "informative_feature_std": informative_feature_std,
        "non_informative_feature_mean": non_informative_feature_mean,
        "non_informative_feature_std": non_informative_feature_std,
        "empirical_means": empirical_means,  # (n_ctx, n_classes, block_size)
        "empirical_counts": empirical_counts,
    }


class SaciPhiCubeNMDataDriven(SaciPhiCubeNMAFAMethod):
    """Forward-Phi using MLE-fitted parameters and empirical (ctx, lbl, pos) means."""

    def __init__(self, *, empirical_means: torch.Tensor,
                 empirical_counts: torch.Tensor, **kwargs):
        super().__init__(**kwargs)
        self._empirical_means = empirical_means  # (n_ctx, n_classes, block_size)
        self._empirical_counts_for_mean = empirical_counts  # (n_ctx, n_classes)

    def _informative_mean(self, *, label: int, position: int,
                          codes: torch.Tensor, device: torch.device):
        """Override: return context-averaged empirical mean for (label, position).

        The base implementation indexes the global binary codes; we substitute
        the average empirical mean across contexts (weighted by sample counts)
        to keep the same signature.
        """
        emp = self._empirical_means.to(device)  # (n_ctx, n_classes, block_size)
        counts = self._empirical_counts_for_mean.to(device)  # (n_ctx, n_classes)
        weights = counts[:, label].float()
        weights_sum = weights.sum().clamp_min(1.0)
        means = emp[:, label, position]  # (n_ctx,)
        weighted_mean = (weights * means).sum() / weights_sum
        return weighted_mean.detach(), self.informative_feature_std

    def _joint_log_posterior(self, masked_features: torch.Tensor,
                              feature_mask: torch.Tensor) -> torch.Tensor:
        """Same structure as parent but uses empirical (ctx, lbl, pos) means."""
        if masked_features.ndim != 2:
            raise ValueError("expects 2D features")
        batch_size, n_features = masked_features.shape
        device = masked_features.device

        prior = -math.log(float(self.n_contexts * self.n_classes))
        logp = torch.full(
            (batch_size, self.n_contexts, self.n_classes),
            prior, dtype=torch.float32, device=device,
        )

        # Context-feature likelihood
        for ctx in range(self.n_contexts):
            for k in range(self.n_contexts):
                observed = feature_mask[:, k]
                if not bool(observed.any()):
                    continue
                mean_value = 1.0 if k == ctx else 0.0
                mean = torch.tensor(mean_value, dtype=torch.float32, device=device)
                lp = -0.5 * ((masked_features[:, k] - mean) / self.context_feature_std).pow(2)
                lp = lp - math.log(self.context_feature_std * math.sqrt(2 * math.pi))
                logp[:, ctx, :] += torch.where(observed, lp, torch.zeros_like(lp)).unsqueeze(-1)

        # Block-feature likelihood with empirical means
        emp = self._empirical_means.to(device)  # (n_ctx, n_classes, block_size)
        for ctx in range(self.n_contexts):
            for label in range(self.n_classes):
                for block in range(self.n_contexts):
                    for position in range(self.block_size):
                        feat_idx = self.n_contexts + block * self.block_size + position
                        observed = feature_mask[:, feat_idx]
                        if not bool(observed.any()):
                            continue
                        if block == ctx:
                            mean = emp[ctx, label, position]
                            std = self.informative_feature_std
                        else:
                            mean = torch.tensor(self.non_informative_feature_mean,
                                                dtype=torch.float32, device=device)
                            std = self.non_informative_feature_std
                        lp = -0.5 * ((masked_features[:, feat_idx] - mean) / std).pow(2)
                        lp = lp - math.log(std * math.sqrt(2 * math.pi))
                        logp[:, ctx, label] += torch.where(observed, lp, torch.zeros_like(lp))

        flat = logp.reshape(batch_size, -1)
        flat = flat - torch.logsumexp(flat, dim=-1, keepdim=True)
        return flat.reshape(batch_size, self.n_contexts, self.n_classes)


def run_one_seed(seed: int, train_data: tuple, test_data: tuple,
                 mc_coalitions: int = 16, mc_value_samples: int = 128,
                 hard_budget: int = 5) -> float:
    train_features, train_labels = train_data
    test_features, test_labels = test_data

    # Fit MLE parameters from training data (independent of evaluation seed)
    params = fit_mle_parameters(train_features, train_labels)
    print(
        f"  MLE: ctx_std={params['context_feature_std']:.4f} "
        f"inf_std={params['informative_feature_std']:.4f} "
        f"non_mean={params['non_informative_feature_mean']:.4f} "
        f"non_std={params['non_informative_feature_std']:.4f}",
        flush=True,
    )

    method = SaciPhiCubeNMDataDriven(
        n_contexts=5, n_classes=8, block_size=10,
        hard_budget=hard_budget,
        context_feature_std=params["context_feature_std"],
        informative_feature_std=params["informative_feature_std"],
        non_informative_feature_mean=params["non_informative_feature_mean"],
        non_informative_feature_std=params["non_informative_feature_std"],
        score_variant="mc_shapley_raw",
        mc_coalitions=mc_coalitions,
        mc_value_samples=mc_value_samples,
        mc_seed=seed,
        empirical_means=params["empirical_means"],
        empirical_counts=params["empirical_counts"],
    )

    # Evaluation loop: for each test example, acquire B features then predict
    correct = 0
    n_test = test_features.shape[0]
    for i in range(n_test):
        feat = test_features[i:i+1].clone()
        label_true = int(test_labels[i].argmax().item())

        # Initial mask: nothing observed
        feature_mask = torch.zeros_like(feat, dtype=torch.bool)
        # Selection mask: which selections (context-group + 50 block features) are taken
        n_selections = 1 + 5 * 10  # 51
        selection_mask = torch.zeros(1, n_selections, dtype=torch.bool)

        # Acquire hard_budget=5 selections greedily by scorer
        for _ in range(hard_budget):
            # Available selections
            avail_indices = [j for j in range(n_selections) if not selection_mask[0, j]]
            if not avail_indices:
                break
            # Use parent's score method to select next action
            scores = method.selection_scores(
                masked_features=torch.where(feature_mask, feat, torch.zeros_like(feat)),
                feature_mask=feature_mask,
                selection_mask=selection_mask,
            )  # (1, n_selections)
            # Pick best available
            best = max(avail_indices, key=lambda j: float(scores[0, j].item()))
            # Reveal that selection
            if best == 0:
                # context-group: reveal all n_contexts context features
                for k in range(5):
                    feature_mask[0, k] = True
            else:
                # individual block feature
                feat_idx = 5 + (best - 1)  # selection 1 -> feature 5, etc.
                feature_mask[0, feat_idx] = True
            selection_mask[0, best] = True

        # Predict
        masked = torch.where(feature_mask, feat, torch.zeros_like(feat))
        post = method._label_posterior(masked, feature_mask)
        pred = int(post.argmax().item())
        if pred == label_true:
            correct += 1

    return correct / n_test


def main():
    print(f"Loading train bundle: {TRAIN_BUNDLE}", flush=True)
    train_dataset, _ = load_bundle(TRAIN_BUNDLE)
    print(f"Loading test bundle: {TEST_BUNDLE}", flush=True)
    test_dataset, _ = load_bundle(TEST_BUNDLE)

    train_features = train_dataset.features
    train_labels = train_dataset.labels
    test_features = test_dataset.features
    test_labels = test_dataset.labels

    print(f"Train: {train_features.shape} | Test: {test_features.shape}", flush=True)

    seeds = [42, 43, 44, 45, 46]
    results = []
    for seed in seeds:
        t0 = time.time()
        acc = run_one_seed(seed, (train_features, train_labels),
                           (test_features, test_labels),
                           mc_coalitions=16, mc_value_samples=128)
        elapsed = time.time() - t0
        print(f"seed={seed} acc={acc:.3f} ({elapsed:.1f}s)", flush=True)
        results.append((seed, acc, elapsed))

    accs = [r[1] for r in results]
    mean = sum(accs) / len(accs)
    sem = (sum((a - mean) ** 2 for a in accs) / (len(accs) - 1)) ** 0.5 / math.sqrt(len(accs))
    ci95 = 1.96 * sem
    print(f"\n=== Summary ===\nmean={mean:.3f} +/- {ci95:.3f} | per-seed: {[f'{a:.3f}' for a in accs]}",
          flush=True)

    out = REPO / "extra/output/forward_phi_data_driven_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "accuracy", "seconds"])
        for s, a, e in results:
            w.writerow([s, a, f"{e:.1f}"])
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
