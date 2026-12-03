#!/usr/bin/env python
"""Run the standalone SCM/BN mechanism probes."""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
from statistics import mean, stdev

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forward_saci.agents import ForwardSACIAgent, GreedyVOIAgent, RandomAgent
from forward_saci.evaluate import evaluate_agent
from forward_saci.synthetic import BENCHMARKS


def parse_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_seed_csv(value: str) -> list[int]:
    return [int(part) for part in parse_csv(value)]


def agent_factory(name: str):
    if name == "forward_saci":
        return lambda: ForwardSACIAgent(n_rollouts=8, exhaustive_sets_max=48)
    if name == "greedy_voi":
        return lambda: GreedyVOIAgent()
    if name == "random":
        return lambda: RandomAgent()
    raise ValueError(f"Unknown method: {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmarks",
        default="r4_parity,pair_d3,pair_d4,pair_d6,deep_chain_n6,strong_confounded",
    )
    parser.add_argument("--methods", default="forward_saci,greedy_voi,random")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    rows: list[dict[str, str | int | float]] = []
    for bench in parse_csv(args.benchmarks):
        if bench not in BENCHMARKS:
            raise ValueError(f"Unknown benchmark {bench}; available={sorted(BENCHMARKS)}")
        factory, budget = BENCHMARKS[bench]
        for method in parse_csv(args.methods):
            for seed in parse_seed_csv(args.seeds):
                summary = evaluate_agent(
                    benchmark=bench,
                    bn_factory=factory,
                    agent_factory=agent_factory(method),
                    budget=budget,
                    seed=seed,
                    trials=args.trials,
                )
                rows.append(
                    {
                        "benchmark": bench,
                        "method": method,
                        "seed": seed,
                        "budget": budget,
                        "trials": args.trials,
                        "accuracy": summary.accuracy,
                    }
                )

    grouped: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        grouped.setdefault((str(row["benchmark"]), str(row["method"])), []).append(float(row["accuracy"]))

    for (bench, method), values in sorted(grouped.items()):
        spread = stdev(values) if len(values) > 1 else 0.0
        print(f"{bench:18s} {method:13s} mean={mean(values):.3f} sd={spread:.3f} n={len(values)}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["benchmark", "method", "seed", "budget", "trials", "accuracy"],
            )
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
