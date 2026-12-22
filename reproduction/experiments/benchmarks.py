"""Evaluate baseline policies on fixed-budget acquisition tasks."""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

from saci.agents import (  # noqa: E402
    GreedyVOIAgent,
    MCTSAgent,
    OracleAgent,
    RandomAgent,
    SACITabularAgent,
)
from saci.algorithms import UnitShapleyCreditGRPOTrainer  # noqa: E402
from saci.envs.categorical_bn import make_parity_multiclass_bn  # noqa: E402
from saci.envs.pgmpy_adapter import load_pgmpy_bn  # noqa: E402
from saci.envs.synthetic_bn import (  # noqa: E402
    make_deep_chain_bn,
    make_pair_informative_bn,
    make_strong_confounded_bn,
)


BENCHES = {
    "r4_parity": dict(
        factory=lambda: make_parity_multiclass_bn(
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
        oracle=False,
    ),
    "pair_d3": dict(
        factory=lambda: make_pair_informative_bn(n_decoys=3),
        budget=3,
        episodes=800,
        eval_seed=710_000,
        oracle=True,
    ),
    "pair_d4": dict(
        factory=lambda: make_pair_informative_bn(n_decoys=4),
        budget=3,
        episodes=800,
        eval_seed=711_000,
        oracle=True,
    ),
    "deep_chain_n6": dict(
        factory=lambda: make_deep_chain_bn(n_chain=6, signal=0.65),
        budget=3,
        episodes=800,
        eval_seed=712_000,
        oracle=True,
    ),
    "strong_confounded": dict(
        factory=lambda: make_strong_confounded_bn(
            n_spurious=3,
            n_true_causes=3,
            confound_strength=0.85,
            true_signal=0.7,
        ),
        budget=3,
        episodes=800,
        eval_seed=720_000,
        oracle=True,
    ),
    "asia": dict(
        factory=lambda: load_pgmpy_bn("asia", target="lung"),
        budget=3,
        episodes=500,
        eval_seed=730_000,
        oracle=True,
    ),
    "child": dict(
        factory=lambda: load_pgmpy_bn("child"),
        budget=3,
        episodes=300,
        eval_seed=740_000,
        oracle=False,
    ),
    "insurance": dict(
        factory=lambda: load_pgmpy_bn("insurance", target="Accident"),
        budget=4,
        episodes=300,
        eval_seed=750_000,
        oracle=False,
    ),
}


def freeze_theta(agent):
    n_actions = agent.n_actions
    theta_final = defaultdict(lambda: np.zeros(n_actions, dtype=float))
    for k, v in agent.theta.items():
        theta_final[k] = v.copy()
    return theta_final


def evaluate(make_agent, bn_factory, n_trials, budget, seed_base):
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


def train_saci_phi(bn_factory, budget, episodes, seed):
    bn0 = bn_factory()
    agent = SACITabularAgent(
        bn0,
        budget,
        seed=seed,
        info_gain_scale=2.0,
        commit_bonus=1.0,
        min_commit_queries=budget,
    )
    trainer = UnitShapleyCreditGRPOTrainer(
        agent=agent,
        bn_factory=bn_factory,
        group_size=8,
        lr=0.3,
        entropy_coef=0.005,
        seed=seed,
        verbose_every=10**9,
    )
    t0 = time.time()
    trainer.train(episodes)
    return freeze_theta(agent), time.time() - t0, len(agent.theta)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benches",
        default="r4_parity,pair_d3,pair_d4,deep_chain_n6,strong_confounded,asia,child",
        help="Comma-separated benchmark names.",
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--eval-trials", type=int, default=300)
    parser.add_argument("--mcts-sims", type=int, default=20)
    parser.add_argument(
        "--out",
        default="results/saci_phi/saci_phi_cpu_suite.csv",
    )
    args = parser.parse_args()

    rows = []
    selected = [b.strip() for b in args.benches.split(",") if b.strip()]
    for bench in selected:
        cfg = BENCHES[bench]
        bn_factory = cfg["factory"]
        budget = cfg["budget"]
        episodes = cfg["episodes"]
        eval_seed = cfg["eval_seed"]
        bn0 = bn_factory()
        print(
            f"\n=== {bench} | budget={budget} | episodes={episodes} | "
            f"obs={len(bn0.observable)} | K={bn0.K} ==="
        )

        for seed in range(args.seeds):
            theta, train_seconds, n_states = train_saci_phi(
                bn_factory,
                budget,
                episodes,
                seed,
            )

            def make_phi(bn, b, s, _theta=theta):
                ag = SACITabularAgent(
                    bn,
                    b,
                    seed=s,
                    min_commit_queries=b,
                )
                ag.theta = _theta
                ag._train_mode = False
                return ag

            acc, q = evaluate(
                make_phi,
                bn_factory,
                args.eval_trials,
                budget,
                eval_seed + seed * 10_000,
            )
            rows.append(
                dict(
                    benchmark=bench,
                    method="saci_phi",
                    seed=seed,
                    accuracy=acc,
                    avg_queries=q,
                    train_seconds=train_seconds,
                    n_states=n_states,
                    budget=budget,
                    episodes=episodes,
                )
            )
            print(
                f"  saci_phi seed={seed} acc={acc:.3f} q={q:.2f} "
                f"train={train_seconds:.1f}s states={n_states}"
            )

        baseline_factories = [
            ("random", lambda bn, b, s: RandomAgent(bn, b, seed=s)),
            ("greedy_voi", lambda bn, b, s: GreedyVOIAgent(bn, b, seed=s)),
            (
                "mcts",
                lambda bn, b, s: MCTSAgent(
                    bn,
                    b,
                    seed=s,
                    n_simulations=args.mcts_sims,
                ),
            ),
        ]
        if cfg["oracle"]:
            baseline_factories.append(
                ("oracle", lambda bn, b, s: OracleAgent(bn, b, seed=s))
            )

        for method, factory in baseline_factories:
            t0 = time.time()
            acc, q = evaluate(
                factory,
                bn_factory,
                args.eval_trials,
                budget,
                eval_seed,
            )
            elapsed = time.time() - t0
            rows.append(
                dict(
                    benchmark=bench,
                    method=method,
                    seed=-1,
                    accuracy=acc,
                    avg_queries=q,
                    train_seconds=0.0,
                    eval_seconds=elapsed,
                    n_states=np.nan,
                    budget=budget,
                    episodes=0,
                )
            )
            print(f"  {method:10s} acc={acc:.3f} q={q:.2f} eval={elapsed:.1f}s")

        out_path = _REPO / args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"  partial saved -> {out_path}")

    df = pd.DataFrame(rows)
    out_path = _REPO / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print("\nSummary:")
    phi = (
        df[df.method == "saci_phi"]
        .groupby("benchmark")
        .agg(
            acc_mean=("accuracy", "mean"),
            acc_std=("accuracy", "std"),
            q_mean=("avg_queries", "mean"),
            train_mean=("train_seconds", "mean"),
        )
        .reset_index()
    )
    print(phi.to_string(index=False))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
