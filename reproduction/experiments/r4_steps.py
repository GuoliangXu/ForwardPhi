"""Measure R4 accuracy after each direct query."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from saci.agents import GreedyVOIAgent, RandomAgent  # noqa: E402
from saci.agents.base import BaseAgent  # noqa: E402
from saci.agents.forward_shapley import ForwardShapleyVOIAgent  # noqa: E402
from saci.envs.categorical_bn import make_parity_multiclass_bn  # noqa: E402
from saci.inference.info_gain import expected_info_gain_query  # noqa: E402


class StaticIGAgent(BaseAgent):
    name = "static_ig"

    def __init__(self, bn, budget: int, seed: int = 0):
        super().__init__(bn, budget, seed)
        self.order = sorted(
            bn.observable,
            key=lambda variable: float(expected_info_gain_query(bn, {}, variable)),
            reverse=True,
        )

    def select_query(self, observations: dict[str, int], remaining_budget: int):
        return next(
            (variable for variable in self.order if variable not in observations),
            None,
        )


def make_bn():
    return make_parity_multiclass_bn(
        n_classes=4,
        n_parity_groups=2,
        parity_size=3,
        n_decoys=4,
        parity_signal=0.95,
        decoy_signal=0.55,
    )


def make_agent(method: str, bn, budget: int, seed: int, n_rollouts: int):
    if method == "forward_phi":
        return ForwardShapleyVOIAgent(
            bn,
            budget,
            seed=seed,
            n_rollouts=n_rollouts,
        )
    if method == "greedy_voi":
        return GreedyVOIAgent(bn, budget, seed=seed)
    if method == "static_ig":
        return StaticIGAgent(bn, budget, seed=seed)
    if method == "random":
        return RandomAgent(bn, budget, seed=seed)
    raise KeyError(method)


def t_ci95(values: pd.Series) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    tcrit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(n, 1.96)
    return float(tcrit * values.std(ddof=1) / math.sqrt(n))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--methods",
        default="forward_phi,greedy_voi,static_ig,random",
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--n-rollouts", type=int, default=16)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO / "results/saci_phi/r4_trajectories",
    )
    args = parser.parse_args()
    methods = [part.strip() for part in args.methods.split(",") if part.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_rows = []
    raw_rows = []

    for seed in range(args.seeds):
        case_bn = make_bn()
        case_bn.seed(700_000 + seed)
        cases = [case_bn.sample() for _ in range(args.trials)]
        for method in methods:
            bn = make_bn()
            agent = make_agent(
                method,
                bn,
                args.budget,
                100_000 * seed + 17,
                args.n_rollouts,
            )
            correct_by_step = np.zeros(args.budget + 1, dtype=float)
            started = time.perf_counter()
            for trial, case in enumerate(cases):
                observations: dict[str, int] = {}
                for step in range(args.budget + 1):
                    predicted = int(np.argmax(bn.posterior(observations)))
                    correct = int(predicted == int(case[bn.target]))
                    correct_by_step[step] += correct
                    raw_rows.append(
                        {
                            "method": method,
                            "seed": seed,
                            "trial": trial,
                            "step": step,
                            "correct": correct,
                            "n_observed": len(observations),
                        }
                    )
                    if step == args.budget:
                        break
                    query = agent.select_query(
                        observations,
                        remaining_budget=args.budget - step,
                    )
                    if query is None:
                        continue
                    observations[query] = int(case[query])
            elapsed = time.perf_counter() - started
            for step, count in enumerate(correct_by_step):
                seed_rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "step": step,
                        "accuracy": float(count / args.trials),
                        "eval_seconds": elapsed,
                        "n_trials": args.trials,
                    }
                )
            print(
                f"seed={seed} {method:12s} "
                f"trajectory="
                + ",".join(f"{value / args.trials:.3f}" for value in correct_by_step)
                + f" eval={elapsed:.2f}s",
                flush=True,
            )

    seed_df = pd.DataFrame(seed_rows)
    summary = seed_df.groupby(["method", "step"], as_index=False).agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        accuracy_n=("accuracy", "count"),
        eval_seconds_mean=("eval_seconds", "mean"),
        n_trials=("n_trials", "first"),
    )
    ci = (
        seed_df.groupby(["method", "step"])["accuracy"]
        .apply(t_ci95)
        .rename("accuracy_ci95")
        .reset_index()
    )
    summary = summary.merge(ci, on=["method", "step"], how="left")
    seed_df.to_csv(
        args.output_dir / "r4_trajectory_per_seed.csv",
        index=False,
    )
    summary.to_csv(
        args.output_dir / "r4_trajectory_summary.csv",
        index=False,
    )
    pd.DataFrame(raw_rows).to_csv(
        args.output_dir / "r4_trajectory_raw.csv",
        index=False,
    )
    print("\n" + summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
