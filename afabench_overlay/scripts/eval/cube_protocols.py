"""CUBE-NM candidate pools, accuracy references, trajectories and timings."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from functools import lru_cache
from pathlib import Path

import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from afabench.common.bundle import load_bundle  # noqa: E402
from afabench.common.saci_phi_methods import SaciPhiCubeNMAFAMethod  # noqa: E402


TRAIN_BUNDLE = REPO / "outputs/cube_nm/0/train.bundle"
TEST_BUNDLE = REPO / "outputs/cube_nm/0/test.bundle"
CLASSIFIER_BUNDLE = (
    REPO
    / "outputs/masked_mlp_classifier.bundle"
)


class TracedCubeNMMethod(SaciPhiCubeNMAFAMethod):
    """Expose the actual shortlist used by the scorer without changing it."""

    def _mc_candidate_pool(self, **kwargs):
        pool = super()._mc_candidate_pool(**kwargs)
        if not hasattr(self, "traced_candidate_pools"):
            self.traced_candidate_pools = {}
        key = self._state_cache_key(
            kwargs["masked_features"],
            kwargs["feature_mask"],
            kwargs["selection_mask"],
        )
        self.traced_candidate_pools[key] = tuple(int(x) for x in pool)
        return pool


def parse_csv(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def t_ci95(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    tcrit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(
        len(values), 1.96
    )
    tensor = torch.tensor(values, dtype=torch.float64)
    return float(tcrit * tensor.std(unbiased=True).item() / math.sqrt(len(values)))


def method_kwargs(dataset) -> dict:
    return {
        "n_contexts": int(dataset.n_contexts),
        "n_classes": int(dataset.label_shape.numel()),
        "block_size": int(dataset.block_size),
        "context_feature_std": float(dataset.context_feature_std),
        "informative_feature_std": float(dataset.informative_feature_std),
        "non_informative_feature_mean": float(
            dataset.non_informative_feature_mean
        ),
        "non_informative_feature_std": float(
            dataset.non_informative_feature_std
        ),
    }


def reveal(
    feature_mask: torch.Tensor,
    selection_mask: torch.Tensor,
    action: int,
    n_contexts: int,
) -> None:
    if action == 0:
        feature_mask[:, :n_contexts] = True
    else:
        feature_mask[:, n_contexts + action - 1] = True
    selection_mask[:, action] = True


def external_prediction(classifier, features, feature_mask) -> int:
    masked = torch.where(feature_mask, features, torch.zeros_like(features))
    probs = classifier(
        masked,
        feature_mask,
        feature_shape=torch.Size([features.shape[-1]]),
    )
    return int(probs.argmax(dim=-1).item())


def exact_prediction(method, features, feature_mask) -> int:
    masked = torch.where(feature_mask, features, torch.zeros_like(features))
    return int(method._label_posterior(masked, feature_mask).argmax(dim=-1).item())


def variant_config(name: str, budget: int) -> dict:
    configs = {
        "legacy_proxy_forced_pool6": {
            "mc_candidate_pool_size": budget + 1,
            "mc_force_context_in_pool": True,
            "mc_candidate_pool_strategy": "proxy",
        },
        "one_step_forced_pool6": {
            "mc_candidate_pool_size": budget + 1,
            "mc_force_context_in_pool": True,
            "mc_candidate_pool_strategy": "one_step",
        },
        "one_step_blind_pool6": {
            "mc_candidate_pool_size": budget + 1,
            "mc_force_context_in_pool": False,
            "mc_candidate_pool_strategy": "one_step",
        },
        "full_pool51": {
            "mc_candidate_pool_size": 51,
            "mc_force_context_in_pool": False,
            "mc_candidate_pool_strategy": "one_step",
        },
    }
    if name not in configs:
        raise KeyError(f"Unknown variant {name}. Known: {sorted(configs)}")
    return configs[name]


def evaluate_variant(
    *,
    variant: str,
    seed: int,
    dataset,
    classifier,
    budget: int,
    mc_coalitions: int,
    mc_value_samples: int,
    n_examples: int,
) -> tuple[list[dict], dict]:
    method = TracedCubeNMMethod(
        **method_kwargs(dataset),
        hard_budget=budget,
        score_variant="mc_shapley_raw",
        mc_coalitions=mc_coalitions,
        mc_value_samples=mc_value_samples,
        mc_seed=seed,
        **variant_config(variant, budget),
    )
    raw_rows: list[dict] = []
    final_exact: list[int] = []
    final_external: list[int] = []
    context_first: list[int] = []
    context_any: list[int] = []
    context_exposure: list[int] = []
    correct_block_rates: list[float] = []
    informative_counts: list[int] = []
    trajectory_seconds: list[float] = []

    for idx in range(n_examples):
        features = dataset.features[idx : idx + 1].clone()
        label = int(dataset.labels[idx].argmax().item())
        true_context = int(features[0, : dataset.n_contexts].argmax().item())
        feature_mask = torch.zeros_like(features, dtype=torch.bool)
        selection_mask = torch.zeros(
            1,
            1 + dataset.n_contexts * dataset.block_size,
            dtype=torch.bool,
        )
        actions: list[int] = []
        pools: list[tuple[int, ...]] = []
        started = time.perf_counter()

        for step in range(1, budget + 1):
            masked = torch.where(
                feature_mask, features, torch.zeros_like(features)
            )
            state_key = method._state_cache_key(
                masked[0],
                feature_mask[0],
                selection_mask[0],
            )
            scores = method.selection_scores(
                masked_features=masked,
                feature_mask=feature_mask,
                selection_mask=selection_mask,
            )
            action = int(scores[0].argmax().item())
            pool = tuple(
                getattr(method, "traced_candidate_pools", {}).get(
                    state_key, ()
                )
            )
            pools.append(pool)
            actions.append(action)
            reveal(feature_mask, selection_mask, action, dataset.n_contexts)
            exact_pred = exact_prediction(method, features, feature_mask)
            external_pred = external_prediction(
                classifier, features, feature_mask
            )
            block = -1 if action == 0 else (action - 1) // dataset.block_size
            position = -1 if action == 0 else (action - 1) % dataset.block_size
            informative = int(
                action != 0
                and block == true_context
                and position
                in {
                    label % dataset.block_size,
                    (label + 1) % dataset.block_size,
                    (label + 2) % dataset.block_size,
                }
            )
            raw_rows.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "example": idx,
                    "step": step,
                    "action": action,
                    "pool_size": len(pool),
                    "context_in_pool": int(0 in pool),
                    "true_context": true_context,
                    "selected_block": block,
                    "selected_position": position,
                    "selected_correct_block": int(
                        action != 0 and block == true_context
                    ),
                    "selected_informative_coordinate": informative,
                    "exact_pred": exact_pred,
                    "external_pred": external_pred,
                    "true_label": label,
                    "exact_correct": int(exact_pred == label),
                    "external_correct": int(external_pred == label),
                }
            )

        trajectory_seconds.append(time.perf_counter() - started)
        final_rows = raw_rows[-budget:]
        final_exact.append(int(final_rows[-1]["exact_correct"]))
        final_external.append(int(final_rows[-1]["external_correct"]))
        context_first.append(int(actions[0] == 0))
        context_any.append(int(0 in actions))
        context_exposure.append(int(any(0 in pool for pool in pools)))
        block_actions = [
            row for row in final_rows if int(row["action"]) != 0
        ]
        correct_block_rates.append(
            sum(int(row["selected_correct_block"]) for row in block_actions)
            / max(len(block_actions), 1)
        )
        informative_counts.append(
            sum(
                int(row["selected_informative_coordinate"])
                for row in final_rows
            )
        )

    seed_row = {
        "variant": variant,
        "seed": seed,
        "n_examples": n_examples,
        "exact_accuracy": sum(final_exact) / n_examples,
        "external_accuracy": sum(final_external) / n_examples,
        "context_first_rate": sum(context_first) / n_examples,
        "context_any_rate": sum(context_any) / n_examples,
        "context_exposed_rate": sum(context_exposure) / n_examples,
        "correct_block_rate": sum(correct_block_rates) / n_examples,
        "informative_coordinates_mean": sum(informative_counts) / n_examples,
        "seconds_total": sum(trajectory_seconds),
        "milliseconds_per_trajectory": (
            1000.0 * sum(trajectory_seconds) / n_examples
        ),
    }
    return raw_rows, seed_row


def cube_prototypes(block_size: int = 10) -> torch.Tensor:
    prototypes = torch.full((8, block_size), 0.5, dtype=torch.float64)
    for label in range(8):
        code = torch.tensor(
            [int(bit) for bit in format(label, "03b")],
            dtype=torch.float64,
        ).flip(-1)
        for offset in range(3):
            prototypes[label, (label + offset) % block_size] = code[offset]
    return prototypes


def nearest_symbol(value: float) -> float:
    return min((0.0, 0.5, 1.0), key=lambda candidate: abs(value - candidate))


def make_noiseless_policy(prototypes: torch.Tensor):
    @lru_cache(maxsize=None)
    def solve(labels: tuple[int, ...], queried: tuple[int, ...]):
        if len(labels) <= 1:
            return 0.0, None
        best_cost = float("inf")
        best_position = None
        for position in range(prototypes.shape[1]):
            if position in queried:
                continue
            partitions: dict[float, list[int]] = {}
            for label in labels:
                symbol = float(prototypes[label, position].item())
                partitions.setdefault(symbol, []).append(label)
            if len(partitions) <= 1:
                continue
            future = 1.0
            for subset in partitions.values():
                probability = len(subset) / len(labels)
                sub_cost, _ = solve(
                    tuple(sorted(subset)),
                    tuple(sorted((*queried, position))),
                )
                future += probability * sub_cost
            if future < best_cost:
                best_cost = future
                best_position = position
        return best_cost, best_position

    return solve


def ceiling_rows(dataset, classifier) -> list[dict]:
    method = SaciPhiCubeNMAFAMethod(
        **method_kwargs(dataset),
        hard_budget=5,
    )
    prototypes = cube_prototypes(dataset.block_size)
    solve = make_noiseless_policy(prototypes)
    masks: dict[str, list[torch.Tensor]] = {
        "context_only": [],
        "theorem_policy_b4": [],
        "label_dependent_three_upper_bound": [],
        "true_context_full_block": [],
        "all_features": [],
    }
    noiseless_resolved = 0

    for idx in range(len(dataset)):
        features = dataset.features[idx : idx + 1]
        label = int(dataset.labels[idx].argmax().item())
        true_context = int(features[0, : dataset.n_contexts].argmax().item())

        context_mask = torch.zeros_like(features, dtype=torch.bool)
        context_mask[:, : dataset.n_contexts] = True
        masks["context_only"].append(context_mask)

        labels = tuple(range(8))
        queried: tuple[int, ...] = ()
        theorem_mask = context_mask.clone()
        for _ in range(3):
            _, position = solve(labels, queried)
            if position is None:
                break
            feature_idx = (
                dataset.n_contexts
                + true_context * dataset.block_size
                + position
            )
            theorem_mask[:, feature_idx] = True
            symbol = nearest_symbol(float(features[0, feature_idx].item()))
            filtered = tuple(
                candidate
                for candidate in labels
                if float(prototypes[candidate, position].item()) == symbol
            )
            if filtered:
                labels = filtered
            queried = tuple(sorted((*queried, position)))
            if len(labels) <= 1:
                break
        masks["theorem_policy_b4"].append(theorem_mask)
        noiseless_resolved += int(len(labels) == 1 and labels[0] == label)

        label_mask = context_mask.clone()
        for offset in range(3):
            position = (label + offset) % dataset.block_size
            label_mask[
                :,
                dataset.n_contexts
                + true_context * dataset.block_size
                + position,
            ] = True
        masks["label_dependent_three_upper_bound"].append(label_mask)

        block_mask = context_mask.clone()
        start = dataset.n_contexts + true_context * dataset.block_size
        block_mask[:, start : start + dataset.block_size] = True
        masks["true_context_full_block"].append(block_mask)
        masks["all_features"].append(torch.ones_like(features, dtype=torch.bool))

    output = []
    for condition, condition_masks in masks.items():
        exact_correct = 0
        external_correct = 0
        acquired = []
        for idx, feature_mask in enumerate(condition_masks):
            features = dataset.features[idx : idx + 1]
            label = int(dataset.labels[idx].argmax().item())
            exact_correct += int(
                exact_prediction(method, features, feature_mask) == label
            )
            external_correct += int(
                external_prediction(classifier, features, feature_mask)
                == label
            )
            n_feature_actions = int(
                feature_mask[:, dataset.n_contexts :].sum().item()
            )
            n_context_action = int(
                feature_mask[:, : dataset.n_contexts].any().item()
            )
            acquired.append(n_context_action + n_feature_actions)
        output.append(
            {
                "condition": condition,
                "n_examples": len(dataset),
                "mean_acquisition_actions": sum(acquired) / len(acquired),
                "exact_accuracy": exact_correct / len(dataset),
                "external_accuracy": external_correct / len(dataset),
                "noisy_values_resolved_by_noiseless_tree": (
                    noiseless_resolved / len(dataset)
                    if condition == "theorem_policy_b4"
                    else float("nan")
                ),
            }
        )
    output.append(
        {
            "condition": "noiseless_theorem_statement",
            "n_examples": 8,
            "mean_acquisition_actions": 3.25,
            "exact_accuracy": 1.0,
            "external_accuracy": float("nan"),
            "noisy_values_resolved_by_noiseless_tree": 1.0,
        }
    )
    return output


def aggregate_seed_rows(seed_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = [
        "exact_accuracy",
        "external_accuracy",
        "context_first_rate",
        "context_any_rate",
        "context_exposed_rate",
        "correct_block_rate",
        "informative_coordinates_mean",
        "milliseconds_per_trajectory",
    ]
    for variant, group in seed_df.groupby("variant", sort=False):
        row = {"variant": variant, "n_seeds": len(group)}
        for metric in metrics:
            values = group[metric].astype(float).tolist()
            row[f"{metric}_mean"] = sum(values) / len(values)
            row[f"{metric}_ci95"] = t_ci95(values)
        rows.append(row)
    return pd.DataFrame(rows)


def trajectory_summary(raw_df: pd.DataFrame) -> pd.DataFrame:
    seed_step = (
        raw_df.groupby(["variant", "seed", "step"], as_index=False)
        .agg(
            exact_accuracy=("exact_correct", "mean"),
            external_accuracy=("external_correct", "mean"),
            context_in_pool_rate=("context_in_pool", "mean"),
        )
    )
    rows = []
    for (variant, step), group in seed_step.groupby(
        ["variant", "step"], sort=False
    ):
        rows.append(
            {
                "variant": variant,
                "step": step,
                "n_seeds": len(group),
                "exact_accuracy_mean": group["exact_accuracy"].mean(),
                "exact_accuracy_ci95": t_ci95(
                    group["exact_accuracy"].tolist()
                ),
                "external_accuracy_mean": group[
                    "external_accuracy"
                ].mean(),
                "external_accuracy_ci95": t_ci95(
                    group["external_accuracy"].tolist()
                ),
                "context_in_pool_rate_mean": group[
                    "context_in_pool_rate"
                ].mean(),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variants",
        default=(
            "legacy_proxy_forced_pool6,one_step_forced_pool6,"
            "one_step_blind_pool6,full_pool51"
        ),
    )
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--budget", type=int, default=5)
    parser.add_argument("--mc-coalitions", type=int, default=16)
    parser.add_argument("--mc-value-samples", type=int, default=128)
    parser.add_argument("--n-examples", type=int, default=200)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO / "extra/output/cube_protocols",
    )
    args = parser.parse_args()

    dataset, _ = load_bundle(TEST_BUNDLE)
    classifier, _ = load_bundle(
        CLASSIFIER_BUNDLE,
        device=torch.device("cpu"),
    )
    n_examples = min(args.n_examples, len(dataset))
    variants = parse_csv(args.variants)
    seeds = [int(x) for x in parse_csv(args.seeds)]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = []
    seed_rows = []
    for variant in variants:
        for seed in seeds:
            print(f"=== {variant} seed={seed} n={n_examples} ===", flush=True)
            raw, seed_row = evaluate_variant(
                variant=variant,
                seed=seed,
                dataset=dataset,
                classifier=classifier,
                budget=args.budget,
                mc_coalitions=args.mc_coalitions,
                mc_value_samples=args.mc_value_samples,
                n_examples=n_examples,
            )
            raw_rows.extend(raw)
            seed_rows.append(seed_row)
            print(json.dumps(seed_row, sort_keys=True), flush=True)
            pd.DataFrame(raw_rows).to_csv(
                args.output_dir / "cube_nm_raw.csv",
                index=False,
            )
            pd.DataFrame(seed_rows).to_csv(
                args.output_dir / "cube_nm_per_seed.csv",
                index=False,
            )

    raw_df = pd.DataFrame(raw_rows)
    seed_df = pd.DataFrame(seed_rows)
    summary = aggregate_seed_rows(seed_df)
    trajectories = trajectory_summary(raw_df)
    ceilings = pd.DataFrame(ceiling_rows(dataset, classifier))

    summary.to_csv(args.output_dir / "cube_nm_summary.csv", index=False)
    trajectories.to_csv(
        args.output_dir / "cube_nm_acquisition_trajectories.csv",
        index=False,
    )
    ceilings.to_csv(args.output_dir / "cube_nm_gap_ceilings.csv", index=False)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "variants": variants,
                "seeds": seeds,
                "budget": args.budget,
                "mc_coalitions": args.mc_coalitions,
                "mc_value_samples": args.mc_value_samples,
                "n_examples": n_examples,
                "test_bundle": str(TEST_BUNDLE.relative_to(REPO)),
                "classifier_bundle": str(CLASSIFIER_BUNDLE.relative_to(REPO)),
                "note": (
                    "The AFABench 100% theorem is noiseless. Current main "
                    "CUBE-NM uses context std 0.1 and feature std 0.3."
                ),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print("\nSummary", flush=True)
    print(summary.to_string(index=False), flush=True)
    print("\nGap ceilings", flush=True)
    print(ceilings.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
