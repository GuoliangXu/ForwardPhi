"""Evaluate the context-retained, known-model ForwardPhi row in Table 2."""

import argparse
from pathlib import Path
from statistics import mean, stdev

import torch

from afabench.common.bundle import load_bundle
from afabench.common.saci_phi_methods import SaciPhiCubeNMAFAMethod
from afabench.common.unmaskers.cube_nm_unmasker import CubeNMUnmasker


@torch.inference_mode()
def accuracy(dataset, cases: int, seed: int) -> float:
    scorer = SaciPhiCubeNMAFAMethod(
        n_contexts=dataset.n_contexts,
        n_classes=dataset.label_shape.numel(),
        block_size=dataset.block_size,
        context_feature_std=dataset.context_feature_std,
        informative_feature_std=dataset.informative_feature_std,
        non_informative_feature_mean=dataset.non_informative_feature_mean,
        non_informative_feature_std=dataset.non_informative_feature_std,
        hard_budget=5, score_variant="mc_shapley_raw",
        mc_coalitions=16, mc_value_samples=128, mc_seed=seed,
        mc_candidate_pool_size=6, mc_candidate_pool_strategy="one_step",
        mc_force_context_in_pool=True,
    )
    unmasker = CubeNMUnmasker(dataset.n_contexts)
    n_actions = unmasker.get_n_selections(dataset.feature_shape)
    correct = 0
    for i in range(cases):
        features = dataset.features[i:i+1]
        mask = torch.zeros_like(features, dtype=torch.bool)
        selected = torch.zeros((1, n_actions), dtype=torch.bool)
        masked = torch.zeros_like(features)
        for _ in range(5):
            choice = scorer.selection_scores(masked, mask, selected).argmax(dim=1)
            mask = unmasker.unmask(masked, mask, features, choice, selected)
            selected[0, choice.item()] = True
            masked = torch.where(mask, features, 0.0)
        prediction = scorer.predict(masked, mask).argmax().item()
        correct += prediction == dataset.labels[i].argmax().item()
    return correct / cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_bundle", type=Path)
    parser.add_argument("--cases", type=int, default=200)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    args = parser.parse_args()
    dataset, manifest = load_bundle(args.test_bundle)
    if (manifest["class_name"] != "CubeNMDataset" or len(dataset) != 200
            or manifest["metadata"].get("seed_for_split") != 42
            or args.test_bundle.name != "test.bundle"):
        parser.error("Use instance 0's 200-case test.bundle from the seed-42 split.")
    if not 1 <= args.cases <= len(dataset):
        parser.error("--cases must be between 1 and 200.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct scoring seeds.")

    scores = []
    for seed in args.seeds:
        score = accuracy(dataset, args.cases, seed)
        print(f"seed={seed} cases={args.cases} accuracy={score:.3f}", flush=True)
        scores.append(score)
    print(f"Mean accuracy: {mean(scores):.3f}")
    if len(scores) == 5:
        print(f"95% CI half-width over five seeds: {2.776 * stdev(scores) / 5**0.5:.3f}")


if __name__ == "__main__":
    main()
