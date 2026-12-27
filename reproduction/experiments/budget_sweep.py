"""Measure evidence credit, acquisition behavior and inference time."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

from saci.agents import GreedyVOIAgent, SACITabularAgent  # noqa: E402
from saci.algorithms import (  # noqa: E402
    BeliefGRPOTrainer,
    UnitInteractionShapleyCreditGRPOTrainer,
)
from saci.envs.categorical_bn import (  # noqa: E402
    make_parity_multiclass_bn,
)

from experiments.policies import (  # noqa: E402
    evaluate,
    freeze_theta,
)


BUDGETS = [3, 4, 5, 6]
METHODS = ["saci_phi_interaction_exact", "grpo_no_shapley", "greedy_voi"]
SEEDS = list(range(5))
EVAL_TRIALS = 300
EPISODES = 1000  # match r4_parity main protocol
EVAL_SEED_BASE = 700_000
GROUP_SIZE = 8
LR = 0.3
ENTROPY_COEF = 0.005


def make_r4_factory():
    """Return a fresh r4_parity BN factory each time it is called."""

    def factory():
        return make_parity_multiclass_bn(
            n_classes=4,
            n_parity_groups=2,
            parity_size=3,
            n_decoys=4,
            parity_signal=0.95,
            decoy_signal=0.55,
        )

    return factory


def make_trainer(method, agent, bn_factory, seed):
    if method == "grpo_no_shapley":
        return BeliefGRPOTrainer(
            agent=agent,
            bn_factory=bn_factory,
            group_size=GROUP_SIZE,
            lr=LR,
            entropy_coef=ENTROPY_COEF,
            seed=seed,
            verbose_every=10**9,
        )
    if method == "saci_phi_interaction_exact":
        return UnitInteractionShapleyCreditGRPOTrainer(
            agent=agent,
            bn_factory=bn_factory,
            group_size=GROUP_SIZE,
            lr=LR,
            entropy_coef=ENTROPY_COEF,
            shapley_permutations=None,
            seed=seed,
            verbose_every=10**9,
        )
    raise ValueError(method)


def main():
    bn_factory = make_r4_factory()
    out_dir = _REPO / "results/saci_phi/budget_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    raw_path = out_dir / "raw.csv"

    for budget in BUDGETS:
        print(f"\n=== r4_parity budget={budget} ===", flush=True)
        for method in METHODS:
            for seed in SEEDS:
                if method == "greedy_voi":
                    t0 = time.time()
                    acc, q = evaluate(
                        lambda bn, b, s: GreedyVOIAgent(bn, b, seed=s),
                        bn_factory,
                        EVAL_TRIALS,
                        budget,
                        EVAL_SEED_BASE + seed * 100_000,
                    )
                    rows.append(
                        dict(
                            benchmark="r4_parity",
                            method=method,
                            seed=seed,
                            budget=budget,
                            accuracy=acc,
                            avg_queries=q,
                            train_seconds=0.0,
                            eval_seconds=time.time() - t0,
                        )
                    )
                    print(
                        f"  {method:30s} seed={seed} B={budget} acc={acc:.3f}",
                        flush=True,
                    )
                    continue

                bn0 = bn_factory()
                agent = SACITabularAgent(
                    bn0,
                    budget,
                    seed=seed,
                    info_gain_scale=2.0,
                    commit_bonus=1.0,
                    min_commit_queries=budget,
                )
                trainer = make_trainer(method, agent, bn_factory, seed)
                t0 = time.time()
                trainer.train(EPISODES)
                train_dt = time.time() - t0

                theta_snap = freeze_theta(agent)

                def make_eval(bn, b, s, _theta=theta_snap):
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
                    make_eval,
                    bn_factory,
                    EVAL_TRIALS,
                    budget,
                    EVAL_SEED_BASE + seed * 100_000,
                )
                eval_dt = time.time() - e0
                rows.append(
                    dict(
                        benchmark="r4_parity",
                        method=method,
                        seed=seed,
                        budget=budget,
                        accuracy=acc,
                        avg_queries=q,
                        train_seconds=train_dt,
                        eval_seconds=eval_dt,
                    )
                )
                pd.DataFrame(rows).to_csv(raw_path, index=False)
                print(
                    f"  {method:30s} seed={seed} B={budget} "
                    f"acc={acc:.3f} train={train_dt:.1f}s",
                    flush=True,
                )

    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["budget", "method"])["accuracy"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary["se"] = summary["std"] / np.sqrt(summary["count"])
    summary["ci95"] = t.ppf(0.975, summary["count"] - 1) * summary["se"]
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(f"\nSaved -> {out_dir}")


if __name__ == "__main__":
    main()
