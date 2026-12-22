"""Shared benchmark definitions and CPU policy experiments."""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

from saci.agents import GreedyVOIAgent, RandomAgent, SACITabularAgent  # noqa: E402
from saci.agents.base import BaseAgent  # noqa: E402
from saci.agents.forward_shapley import ForwardShapleyVOIAgent  # noqa: E402
from saci.algorithms import (  # noqa: E402
    BeliefGRPOTrainer,
    ForwardShapleyActorGRPOTrainer,
    KLHarsanyiInteractionReturnGRPOTrainer,
    UnitBeliefConditionalKLGatedResidualGRPOTrainer,
    UnitInteractionShapleyCreditGRPOTrainer,
    UnitKLGatedResidualCreditGRPOTrainer,
    UnitShapleyCreditGRPOTrainer,
)
from saci.envs.categorical_bn import (  # noqa: E402
    make_multiclass_diagnostic_bn,
    make_parity_multiclass_bn,
)
from saci.envs.pgmpy_adapter import load_pgmpy_bn  # noqa: E402
from saci.envs.synthetic_bn import (  # noqa: E402
    make_deep_chain_bn,
    make_pair_informative_bn,
    make_strong_confounded_bn,
)
from saci.inference.info_gain import entropy, expected_info_gain_query  # noqa: E402


@dataclass(frozen=True)
class BenchSpec:
    name: str
    factory: Callable
    budget: int
    episodes: int
    eval_seed: int
    family: str
    note: str = ""


class StaticIGAgent(BaseAgent):
    """Fixed singleton-IG ordering baseline."""

    name = "static_ig"

    def __init__(self, bn, budget: int, seed: int = 0):
        super().__init__(bn, budget, seed)
        self.order = sorted(
            bn.observable,
            key=lambda v: float(expected_info_gain_query(bn, {}, v)),
            reverse=True,
        )

    def select_query(self, observations: dict[str, int], remaining_budget: int):
        for v in self.order:
            if v not in observations:
                return v
        return None


_OBS_SUBSET_CACHE: dict[tuple[str, str | None, int], tuple[str, ...]] = {}


def _ranked_observable_subset(
    name: str,
    target: str | None,
    n_observable: int,
) -> tuple[str, ...]:
    key = (name, target, n_observable)
    cached = _OBS_SUBSET_CACHE.get(key)
    if cached is not None:
        return cached
    bn = load_pgmpy_bn(name, target=target)
    rows = []
    for v in sorted(bn.observable):
        try:
            score = float(expected_info_gain_query(bn, {}, v))
        except Exception:
            score = -1.0
        rows.append((score, v))
    rows.sort(reverse=True)
    selected = tuple(v for _, v in rows[: min(n_observable, len(rows))])
    _OBS_SUBSET_CACHE[key] = selected
    return selected


def pgmpy_subset_factory(
    name: str,
    *,
    target: str | None = None,
    n_observable: int = 12,
) -> Callable:
    def factory():
        selected = _ranked_observable_subset(name, target, n_observable)
        return load_pgmpy_bn(name, target=target, observable=set(selected))

    factory.__name__ = f"{name}_top{n_observable}"
    return factory


def build_specs() -> dict[str, BenchSpec]:
    specs = [
        BenchSpec(
            "r4_parity",
            lambda: make_parity_multiclass_bn(
                n_classes=4,
                n_parity_groups=2,
                parity_size=3,
                n_decoys=4,
                parity_signal=0.95,
                decoy_signal=0.55,
            ),
            budget=4,
            episodes=1000,
            eval_seed=700_000,
            family="synthetic_synergy",
            note="4-class parity; singleton IG is near zero for critical features.",
        ),
        BenchSpec(
            "r8_parity",
            lambda: make_parity_multiclass_bn(
                n_classes=8,
                n_parity_groups=3,
                parity_size=3,
                n_decoys=6,
                parity_signal=0.95,
                decoy_signal=0.55,
            ),
            budget=6,
            episodes=1400,
            eval_seed=701_000,
            family="synthetic_synergy",
            note="larger-budget parity stress test for sampled Shapley.",
        ),
        BenchSpec(
            "pair_d3",
            lambda: make_pair_informative_bn(n_decoys=3),
            budget=3,
            episodes=800,
            eval_seed=710_000,
            family="synthetic_synergy",
        ),
        BenchSpec(
            "pair_d4",
            lambda: make_pair_informative_bn(n_decoys=4),
            budget=3,
            episodes=850,
            eval_seed=710_500,
            family="synthetic_synergy",
        ),
        BenchSpec(
            "pair_d6",
            lambda: make_pair_informative_bn(n_decoys=6),
            budget=3,
            episodes=900,
            eval_seed=711_000,
            family="synthetic_synergy",
        ),
        BenchSpec(
            "pair_d8",
            lambda: make_pair_informative_bn(n_decoys=8),
            budget=3,
            episodes=1000,
            eval_seed=712_000,
            family="synthetic_synergy",
        ),
        BenchSpec(
            "deep_chain_n6",
            lambda: make_deep_chain_bn(n_chain=6, signal=0.65),
            budget=3,
            episodes=800,
            eval_seed=720_000,
            family="synthetic_low_synergy",
        ),
        BenchSpec(
            "deep_chain_n8",
            lambda: make_deep_chain_bn(n_chain=8, signal=0.65),
            budget=3,
            episodes=900,
            eval_seed=721_000,
            family="synthetic_low_synergy",
        ),
        BenchSpec(
            "strong_confounded",
            lambda: make_strong_confounded_bn(
                n_spurious=3,
                n_true_causes=3,
                confound_strength=0.85,
                true_signal=0.7,
            ),
            budget=3,
            episodes=800,
            eval_seed=730_000,
            family="synthetic_low_synergy",
        ),
        BenchSpec(
            "multiclass_k6",
            lambda: make_multiclass_diagnostic_bn(
                n_classes=6,
                n_decoy_pairs=3,
                n_features_per_class=2,
                decoy_signal=0.58,
                feature_signal=0.82,
            ),
            budget=4,
            episodes=1000,
            eval_seed=731_000,
            family="synthetic_mixed",
        ),
        BenchSpec(
            "asia",
            lambda: load_pgmpy_bn("asia", target="lung"),
            budget=3,
            episodes=500,
            eval_seed=740_000,
            family="pgmpy_full",
        ),
        BenchSpec(
            "child",
            lambda: load_pgmpy_bn("child"),
            budget=3,
            episodes=350,
            eval_seed=741_000,
            family="pgmpy_full",
        ),
        BenchSpec(
            "insurance_top12",
            pgmpy_subset_factory("insurance", target="Accident", n_observable=12),
            budget=4,
            episodes=350,
            eval_seed=742_000,
            family="pgmpy_topig",
            note="fixed top-IG observable subset from a 27-node BN.",
        ),
        BenchSpec(
            "alarm_top12",
            pgmpy_subset_factory("alarm", target="DISCONNECT", n_observable=12),
            budget=4,
            episodes=250,
            eval_seed=743_000,
            family="pgmpy_topig",
            note="fixed top-IG observable subset from a 37-node BN.",
        ),
        BenchSpec(
            "win95pts_top12",
            pgmpy_subset_factory("win95pts", n_observable=12),
            budget=4,
            episodes=220,
            eval_seed=744_000,
            family="pgmpy_topig",
            note="fixed top-IG observable subset from a 76-node BN.",
        ),
        BenchSpec(
            "hailfinder_top12",
            pgmpy_subset_factory("hailfinder", n_observable=12),
            budget=4,
            episodes=180,
            eval_seed=745_000,
            family="pgmpy_topig",
            note="fixed top-IG observable subset from a 56-node BN.",
        ),
    ]
    return {s.name: s for s in specs}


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


def freeze_theta(agent: SACITabularAgent):
    n_actions = agent.n_actions
    theta_final = defaultdict(lambda: np.zeros(n_actions, dtype=float))
    for k, v in agent.theta.items():
        theta_final[k] = v.copy()
    return theta_final


def evaluate(make_agent, bn_factory, n_trials: int, budget: int, seed_base: int):
    correct = 0
    n_q = 0
    for trial in range(n_trials):
        bn = bn_factory()
        bn.seed(seed_base + trial)
        true = bn.sample()
        ag = make_agent(bn, budget, seed_base + trial)
        ep = ag.run_episode(true)
        correct += ep["correct"]
        n_q += ep["n_queries"]
    return correct / n_trials, n_q / n_trials


def train_policy(
    method: str,
    bn_factory,
    budget: int,
    episodes: int,
    seed: int,
    group_size: int,
    lr: float,
    entropy_coef: float,
    shapley_permutations: int | None,
    forward_rollouts: int = 8,
    forward_exhaustive_sets_max: int = 0,
    forward_future_aggregation: str = "max",
):
    bn0 = bn_factory()
    agent = SACITabularAgent(
        bn0,
        budget,
        seed=seed,
        info_gain_scale=2.0,
        commit_bonus=1.0,
        min_commit_queries=budget,
    )
    if method == "grpo_no_shapley":
        trainer = BeliefGRPOTrainer(
            agent=agent,
            bn_factory=bn_factory,
            group_size=group_size,
            lr=lr,
            entropy_coef=entropy_coef,
            seed=seed,
            verbose_every=10**9,
        )
    elif method == "saci_phi_exact":
        trainer = UnitShapleyCreditGRPOTrainer(
            agent=agent,
            bn_factory=bn_factory,
            group_size=group_size,
            lr=lr,
            entropy_coef=entropy_coef,
            shapley_permutations=None,
            seed=seed,
            verbose_every=10**9,
        )
    elif method == "saci_phi_sampled":
        trainer = UnitShapleyCreditGRPOTrainer(
            agent=agent,
            bn_factory=bn_factory,
            group_size=group_size,
            lr=lr,
            entropy_coef=entropy_coef,
            shapley_permutations=shapley_permutations,
            seed=seed,
            verbose_every=10**9,
        )
    elif method == "saci_phi_interaction_exact":
        trainer = UnitInteractionShapleyCreditGRPOTrainer(
            agent=agent,
            bn_factory=bn_factory,
            group_size=group_size,
            lr=lr,
            entropy_coef=entropy_coef,
            shapley_permutations=None,
            seed=seed,
            verbose_every=10**9,
        )
    elif method == "saci_phi_interaction_sampled":
        trainer = UnitInteractionShapleyCreditGRPOTrainer(
            agent=agent,
            bn_factory=bn_factory,
            group_size=group_size,
            lr=lr,
            entropy_coef=entropy_coef,
            shapley_permutations=shapley_permutations,
            seed=seed,
            verbose_every=10**9,
        )
    elif method == "saci_phi_kl_harsanyi":
        trainer = KLHarsanyiInteractionReturnGRPOTrainer(
            agent=agent,
            bn_factory=bn_factory,
            group_size=group_size,
            lr=lr,
            entropy_coef=entropy_coef,
            interaction_scale=1.0,
            seed=seed,
            verbose_every=10**9,
        )
    elif method == "saci_phi_kl_gated":
        trainer = UnitKLGatedResidualCreditGRPOTrainer(
            agent=agent,
            bn_factory=bn_factory,
            group_size=group_size,
            lr=lr,
            entropy_coef=entropy_coef,
            seed=seed,
            verbose_every=10**9,
        )
    elif method == "saci_phi_bc_kl_gated":
        trainer = UnitBeliefConditionalKLGatedResidualGRPOTrainer(
            agent=agent,
            bn_factory=bn_factory,
            group_size=group_size,
            lr=lr,
            entropy_coef=entropy_coef,
            seed=seed,
            verbose_every=10**9,
        )
    elif method == "saci_phi_forward_actor":
        trainer = ForwardShapleyActorGRPOTrainer(
            agent=agent,
            bn_factory=bn_factory,
            group_size=group_size,
            lr=lr,
            entropy_coef=entropy_coef,
            n_rollouts=forward_rollouts,
            exhaustive_sets_max=forward_exhaustive_sets_max,
            future_aggregation=forward_future_aggregation,
            seed=seed,
            verbose_every=10**9,
        )
    else:
        raise ValueError(f"Unknown train method: {method}")

    t0 = time.time()
    trainer.train(episodes)
    return freeze_theta(agent), time.time() - t0, len(agent.theta)


def cardinality(bn, variable: str) -> int:
    if hasattr(bn, "cardinalities"):
        return int(bn.cardinalities[variable])
    return 2


def expected_utility_exact(bn, variables: tuple[str, ...]) -> float:
    if not variables:
        return 0.0
    h0 = entropy(bn.posterior({}))
    expected_h = 0.0
    ranges = [range(cardinality(bn, v)) for v in variables]
    for values in product(*ranges):
        obs = {}
        p = 1.0
        for v, val in zip(variables, values):
            marg = bn.evidence_marginal(v, obs)
            p *= float(marg[val])
            obs[v] = int(val)
        if p <= 1e-12:
            continue
        expected_h += p * entropy(bn.posterior(obs))
    return h0 - expected_h


def expected_utility_mc(
    bn_factory,
    variables: tuple[str, ...],
    n_samples: int,
    seed: int,
) -> float:
    if not variables:
        return 0.0
    bn = bn_factory()
    h0 = entropy(bn.posterior({}))
    entropies = []
    for i in range(n_samples):
        bn.seed(seed + i)
        sample = bn.sample()
        obs = {v: int(sample[v]) for v in variables}
        entropies.append(entropy(bn.posterior(obs)))
    return h0 - float(np.mean(entropies))


def compute_synergy(
    bench: str,
    spec: BenchSpec,
    max_combos: int,
    top_k: int,
    mc_samples: int,
    seed: int,
) -> dict:
    bn = spec.factory()
    observable = sorted(bn.observable)
    singleton_ig = {v: float(expected_info_gain_query(bn, {}, v)) for v in observable}
    total_combos = sum(math.comb(len(observable), r) for r in range(2, spec.budget + 1))
    exact_inference = bool(getattr(bn, "_exact_inference", True))
    if total_combos <= max_combos:
        pool = observable
        mode = "all_exact" if exact_inference else "all_mc"
    else:
        pool = sorted(observable, key=lambda x: singleton_ig[x], reverse=True)[:top_k]
        mode = f"top{top_k}_by_singleton_ig"

    rows = []
    for r in range(2, min(spec.budget, len(pool)) + 1):
        for combo in combinations(pool, r):
            if len(rows) >= max_combos:
                break
            outcome_count = 1
            for v in combo:
                outcome_count *= cardinality(bn, v)
            if exact_inference and outcome_count <= 512:
                utility = expected_utility_exact(bn, combo)
            else:
                utility = expected_utility_mc(
                    spec.factory,
                    combo,
                    n_samples=mc_samples,
                    seed=seed + len(rows) * 10_000,
                )
            singleton_sum = sum(singleton_ig[v] for v in combo)
            rows.append(
                dict(
                    combo=";".join(combo),
                    size=len(combo),
                    utility=utility,
                    singleton_sum=singleton_sum,
                    synergy=utility - singleton_sum,
                )
            )
        if len(rows) >= max_combos:
            break

    if not rows:
        return dict(
            benchmark=bench,
            max_synergy=0.0,
            raw_max_synergy=0.0,
            best_synergy_set="",
            combo_mode=mode,
            n_combos=0,
        )

    best = max(rows, key=lambda x: x["synergy"])
    synergies = np.array([x["synergy"] for x in rows], dtype=float)
    return dict(
        benchmark=bench,
        budget=spec.budget,
        family=spec.family,
        n_nodes=len(bn.nodes),
        n_observable=len(observable),
        target=bn.target,
        target_cardinality=bn.K,
        combo_mode=mode,
        n_combos=len(rows),
        max_synergy=max(0.0, float(best["synergy"])),
        raw_max_synergy=float(best["synergy"]),
        mean_synergy=float(np.mean(synergies)),
        positive_synergy_frac=float(np.mean(synergies > 0.0)),
        best_synergy_set=best["combo"],
        best_synergy_utility=float(best["utility"]),
        best_synergy_singleton_sum=float(best["singleton_sum"]),
        synergy_mc_samples=mc_samples if not exact_inference else 0,
    )


def summarize_results(raw: pd.DataFrame) -> pd.DataFrame:
    summary = raw.groupby(["benchmark", "method"], as_index=False).agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        accuracy_n=("accuracy", "count"),
        accuracy_min=("accuracy", "min"),
        accuracy_max=("accuracy", "max"),
        avg_queries_mean=("avg_queries", "mean"),
        train_seconds_mean=("train_seconds", "mean"),
        eval_seconds_mean=("eval_seconds", "mean"),
        n_states_mean=("n_states", "mean"),
        budget=("budget", "first"),
        episodes=("episodes", "first"),
        shapley_permutations=("shapley_permutations", "first"),
    )
    summary["accuracy_se"] = summary["accuracy_std"] / np.sqrt(summary["accuracy_n"])
    summary["accuracy_ci95"] = [
        t_critical_95(int(n)) * se
        for n, se in zip(summary["accuracy_n"], summary["accuracy_se"])
    ]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benches",
        default=(
            "r4_parity,r8_parity,pair_d3,pair_d6,pair_d8,deep_chain_n6,"
            "deep_chain_n8,strong_confounded,multiclass_k6,asia,child,"
            "insurance_top12,alarm_top12,win95pts_top12,hailfinder_top12"
        ),
    )
    parser.add_argument(
        "--methods",
        default="saci_phi_sampled,grpo_no_shapley,greedy_voi,random",
    )
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--eval-trials", type=int, default=300)
    parser.add_argument("--episode-scale", type=float, default=1.0)
    parser.add_argument("--shapley-permutations", type=int, default=32)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.3)
    parser.add_argument("--entropy-coef", type=float, default=0.005)
    parser.add_argument("--forward-rollouts", type=int, default=16)
    parser.add_argument("--forward-exhaustive-sets-max", type=int, default=128)
    parser.add_argument("--forward-candidate-top-k", type=int, default=0)
    parser.add_argument(
        "--forward-future-aggregation",
        choices=["mean", "max"],
        default="max",
    )
    parser.add_argument("--max-synergy-combos", type=int, default=1500)
    parser.add_argument("--synergy-top-k", type=int, default=10)
    parser.add_argument("--synergy-mc-samples", type=int, default=64)
    parser.add_argument("--skip-synergy", action="store_true")
    parser.add_argument(
        "--out-dir",
        default="results/saci_phi/expanded_policy",
    )
    args = parser.parse_args()

    specs = build_specs()
    benches = parse_csv(args.benches)
    methods = parse_csv(args.methods)
    out_dir = _REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "saci_phi_expanded_policy_raw.csv"
    summary_path = out_dir / "saci_phi_expanded_policy_summary.csv"
    synergy_path = out_dir / "saci_phi_expanded_policy_synergy.csv"
    joined_path = out_dir / "saci_phi_expanded_policy_joined.csv"

    rows: list[dict] = []
    for bench in benches:
        if bench not in specs:
            raise KeyError(f"Unknown benchmark {bench}. Known: {sorted(specs)}")
        spec = specs[bench]
        bn0 = spec.factory()
        episodes = max(1, int(round(spec.episodes * args.episode_scale)))
        print(
            f"\n=== {bench} | family={spec.family} | nodes={len(bn0.nodes)} "
            f"obs={len(bn0.observable)} K={bn0.K} budget={spec.budget} "
            f"episodes={episodes} ===",
            flush=True,
        )
        if spec.note:
            print(f"  note: {spec.note}", flush=True)

        for method in methods:
            if method in {
                "saci_phi_sampled",
                "saci_phi_exact",
                "saci_phi_interaction_sampled",
                "saci_phi_interaction_exact",
                "saci_phi_kl_harsanyi",
                "saci_phi_kl_gated",
                "saci_phi_bc_kl_gated",
                "saci_phi_forward_actor",
                "grpo_no_shapley",
            }:
                for seed in range(args.seeds):
                    t0 = time.time()
                    theta, train_seconds, n_states = train_policy(
                        method,
                        spec.factory,
                        spec.budget,
                        episodes,
                        seed,
                        args.group_size,
                        args.lr,
                        args.entropy_coef,
                        args.shapley_permutations,
                        args.forward_rollouts,
                        args.forward_exhaustive_sets_max,
                        args.forward_future_aggregation,
                    )

                    def make_trained(bn, b, s, _theta=theta):
                        ag = SACITabularAgent(
                            bn,
                            b,
                            seed=s,
                            min_commit_queries=b,
                        )
                        ag.theta = _theta
                        ag._train_mode = False
                        return ag

                    e0 = time.time()
                    acc, q = evaluate(
                        make_trained,
                        spec.factory,
                        args.eval_trials,
                        spec.budget,
                        spec.eval_seed + seed * 100_000,
                    )
                    eval_seconds = time.time() - e0
                    row = dict(
                        benchmark=bench,
                        family=spec.family,
                        method=method,
                        seed=seed,
                        accuracy=acc,
                        avg_queries=q,
                        train_seconds=train_seconds,
                        eval_seconds=eval_seconds,
                        n_states=n_states,
                        budget=spec.budget,
                        episodes=episodes,
                        shapley_permutations=(
                            args.shapley_permutations
                            if method
                            in {
                                "saci_phi_sampled",
                                "saci_phi_interaction_sampled",
                            }
                            else 0
                        ),
                        total_seconds=time.time() - t0,
                    )
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(raw_path, index=False)
                    print(
                        f"  {method:18s} seed={seed} acc={acc:.3f} "
                        f"q={q:.2f} train={train_seconds:.1f}s "
                        f"eval={eval_seconds:.1f}s states={n_states}",
                        flush=True,
                    )
            elif method in {"greedy_voi", "static_ig", "random", "forward_saci_phi"}:
                if method == "greedy_voi":
                    factory = lambda bn, b, s: GreedyVOIAgent(bn, b, seed=s)
                elif method == "static_ig":
                    factory = lambda bn, b, s: StaticIGAgent(bn, b, seed=s)
                elif method == "forward_saci_phi":
                    factory = lambda bn, b, s: ForwardShapleyVOIAgent(
                        bn,
                        b,
                        seed=s,
                        n_rollouts=args.forward_rollouts,
                        exhaustive_sets_max=args.forward_exhaustive_sets_max,
                        future_aggregation=args.forward_future_aggregation,
                        candidate_top_k=(
                            args.forward_candidate_top_k
                            if args.forward_candidate_top_k > 0
                            else None
                        ),
                    )
                else:
                    factory = lambda bn, b, s: RandomAgent(bn, b, seed=s)
                for seed in range(args.seeds):
                    e0 = time.time()
                    acc, q = evaluate(
                        factory,
                        spec.factory,
                        args.eval_trials,
                        spec.budget,
                        spec.eval_seed + seed * 100_000,
                    )
                    eval_seconds = time.time() - e0
                    row = dict(
                        benchmark=bench,
                        family=spec.family,
                        method=method,
                        seed=seed,
                        accuracy=acc,
                        avg_queries=q,
                        train_seconds=0.0,
                        eval_seconds=eval_seconds,
                        n_states=np.nan,
                        budget=spec.budget,
                        episodes=0,
                        shapley_permutations=0,
                        total_seconds=eval_seconds,
                    )
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(raw_path, index=False)
                    print(
                        f"  {method:18s} seed={seed} acc={acc:.3f} "
                        f"q={q:.2f} eval={eval_seconds:.1f}s",
                        flush=True,
                    )
            else:
                raise ValueError(f"Unknown method: {method}")

    raw = pd.DataFrame(rows)
    summary = summarize_results(raw)
    summary.to_csv(summary_path, index=False)

    if args.skip_synergy:
        joined = summary
    else:
        synergy_rows = []
        for bench in benches:
            print(f"\n=== synergy: {bench} ===", flush=True)
            row = compute_synergy(
                bench,
                specs[bench],
                max_combos=args.max_synergy_combos,
                top_k=args.synergy_top_k,
                mc_samples=args.synergy_mc_samples,
                seed=900_000,
            )
            synergy_rows.append(row)
            print(
                f"  max_syn={row['max_synergy']:.4f} "
                f"best={row['best_synergy_set']} mode={row['combo_mode']}",
                flush=True,
            )
        synergy = pd.DataFrame(synergy_rows)
        synergy.to_csv(synergy_path, index=False)
        joined = summary.merge(
            synergy,
            on="benchmark",
            how="left",
            suffixes=("", "_synergy"),
        )

    base = joined.pivot_table(
        index="benchmark",
        columns="method",
        values="accuracy_mean",
        aggfunc="first",
    )
    for baseline in ["greedy_voi", "grpo_no_shapley", "random"]:
        if baseline in base.columns and "saci_phi_sampled" in base.columns:
            delta = (base["saci_phi_sampled"] - base[baseline]).rename(
                f"delta_{baseline}"
            )
            joined = joined.merge(delta.reset_index(), on="benchmark", how="left")
    joined.to_csv(joined_path, index=False)

    display_cols = [
        "benchmark",
        "method",
        "accuracy_mean",
        "accuracy_ci95",
        "delta_greedy_voi",
        "delta_grpo_no_shapley",
        "max_synergy",
    ]
    display_cols = [c for c in display_cols if c in joined.columns]
    print("\nSummary:")
    print(joined[display_cols].to_string(index=False))
    print(f"\nSaved raw -> {raw_path}")
    print(f"Saved summary -> {summary_path}")
    print(f"Saved joined -> {joined_path}")


if __name__ == "__main__":
    main()
