"""Measure R4 and pair_d3 accuracy across training checkpoints (Figure 6)."""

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

from experiments.policies import (  # noqa: E402
    build_specs,
    evaluate,
    freeze_theta,
)


BENCH_NAMES = ["r4_parity", "pair_d3"]
LEARNED_METHODS = ["saci_phi_interaction_exact", "grpo_no_shapley"]
SEEDS = list(range(5))
MILESTONES_R4 = [50, 100, 200, 400, 600, 800, 1000]
MILESTONES_PAIR = [25, 50, 100, 200, 400, 600, 800]
EVAL_TRIALS = 300
GROUP_SIZE = 8
LR = 0.3
ENTROPY_COEF = 0.005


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
    specs = build_specs()
    out_dir = _REPO / "results/saci_phi/sample_efficiency"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    raw_path = out_dir / "raw.csv"

    for bench_name in BENCH_NAMES:
        spec = specs[bench_name]
        milestones = MILESTONES_R4 if bench_name == "r4_parity" else MILESTONES_PAIR
        max_eps = max(milestones)
        print(
            f"\n=== {bench_name} budget={spec.budget} max_eps={max_eps} ===", flush=True
        )

        # Static Greedy VOI reference (no training).
        for seed in SEEDS:
            t0 = time.time()
            acc, q = evaluate(
                lambda bn, b, s: GreedyVOIAgent(bn, b, seed=s),
                spec.factory,
                EVAL_TRIALS,
                spec.budget,
                spec.eval_seed + seed * 100_000,
            )
            for ep in milestones:  # broadcast greedy across milestones for plotting
                rows.append(
                    dict(
                        benchmark=bench_name,
                        method="greedy_voi",
                        seed=seed,
                        episodes=ep,
                        accuracy=acc,
                        avg_queries=q,
                        train_seconds=0.0,
                        eval_seconds=time.time() - t0,
                    )
                )
            print(f"  greedy_voi              seed={seed} acc={acc:.3f}", flush=True)

        # Learned methods with incremental training.
        for method in LEARNED_METHODS:
            for seed in SEEDS:
                bn0 = spec.factory()
                agent = SACITabularAgent(
                    bn0,
                    spec.budget,
                    seed=seed,
                    info_gain_scale=2.0,
                    commit_bonus=1.0,
                    min_commit_queries=spec.budget,
                )
                trainer = make_trainer(method, agent, spec.factory, seed)
                cur_eps = 0
                for target_eps in milestones:
                    delta = target_eps - cur_eps
                    if delta <= 0:
                        continue
                    t0 = time.time()
                    trainer.train(delta)
                    train_dt = time.time() - t0
                    cur_eps = target_eps

                    # Snapshot theta and evaluate at this milestone.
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
                        spec.factory,
                        EVAL_TRIALS,
                        spec.budget,
                        spec.eval_seed + seed * 100_000,
                    )
                    eval_dt = time.time() - e0
                    rows.append(
                        dict(
                            benchmark=bench_name,
                            method=method,
                            seed=seed,
                            episodes=target_eps,
                            accuracy=acc,
                            avg_queries=q,
                            train_seconds=train_dt,
                            eval_seconds=eval_dt,
                        )
                    )
                    pd.DataFrame(rows).to_csv(raw_path, index=False)
                    print(
                        f"  {method:30s} seed={seed} ep={target_eps:5d} "
                        f"acc={acc:.3f} train={train_dt:.1f}s",
                        flush=True,
                    )

    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["benchmark", "method", "episodes"])["accuracy"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary["se"] = summary["std"] / np.sqrt(summary["count"])
    summary["ci95"] = t.ppf(0.975, summary["count"] - 1) * summary["se"]
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(f"\nSaved -> {out_dir}")


if __name__ == "__main__":
    main()
