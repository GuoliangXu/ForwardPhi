"""Benchmark adapters for GDFS, XRank, SEFA, ACO and DGAFA."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO))

from experiments.benchmarks import BENCHES, evaluate  # noqa: E402
from experiments.policies import build_specs  # noqa: E402
from saci.agents import GreedyVOIAgent, MCTSAgent, OracleAgent, RandomAgent  # noqa: E402
from saci.agents.base import BaseAgent  # noqa: E402
from saci.inference.info_gain import expected_info_gain_query  # noqa: E402


_EXPANDED_SPECS = None


class StaticIGAgent(BaseAgent):
    """Fixed top-singleton-IG acquisition order computed at the empty state."""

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


def get_expanded_specs():
    global _EXPANDED_SPECS
    if _EXPANDED_SPECS is None:
        _EXPANDED_SPECS = build_specs()
    return _EXPANDED_SPECS


def get_bench_cfg(bench: str) -> dict:
    """Resolve both legacy CPU-suite and expanded-suite benchmark names."""
    expanded = get_expanded_specs()
    if bench in expanded:
        spec = expanded[bench]
        return dict(
            factory=spec.factory,
            budget=spec.budget,
            eval_seed=spec.eval_seed,
            oracle=False,
        )
    if bench in BENCHES:
        return BENCHES[bench]
    raise KeyError(
        f"Unknown benchmark {bench}. Known: {sorted(set(BENCHES) | set(expanded))}"
    )


def parse_csv(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def parse_int_csv(value: str) -> list[int]:
    out = []
    for item in parse_csv(value):
        out.append(int(item))
    return out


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


def summarize_long(raw: pd.DataFrame) -> pd.DataFrame:
    summary = raw.groupby(["benchmark", "method"], as_index=False).agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        accuracy_n=("accuracy", "count"),
        avg_queries_mean=("avg_queries", "mean"),
        eval_seconds_mean=("eval_seconds", "mean"),
    )
    summary["accuracy_se"] = summary["accuracy_std"] / np.sqrt(summary["accuracy_n"])
    summary["accuracy_ci95"] = [
        t_critical_95(int(n)) * se
        for n, se in zip(summary["accuracy_n"], summary["accuracy_se"])
    ]
    return summary


def summarize_with_saci(summary: pd.DataFrame, saci_results: Path) -> pd.DataFrame:
    out = summary.copy()
    if not saci_results.exists():
        return out

    df = pd.read_csv(saci_results)
    phi = df[df.method == "saci_phi"].copy()
    if phi.empty:
        return out

    phi_summary = phi.groupby("benchmark", as_index=False).agg(
        saci_phi_mean=("accuracy", "mean"),
        saci_phi_std=("accuracy", "std"),
        saci_phi_n=("accuracy", "count"),
    )
    phi_summary["saci_phi_se"] = phi_summary["saci_phi_std"] / np.sqrt(
        phi_summary["saci_phi_n"]
    )
    phi_summary["saci_phi_ci95"] = [
        t_critical_95(int(n)) * se
        for n, se in zip(phi_summary["saci_phi_n"], phi_summary["saci_phi_se"])
    ]
    out = out.merge(phi_summary, on="benchmark", how="left")
    out["saci_phi_minus_baseline"] = out["saci_phi_mean"] - out["accuracy_mean"]
    return out


def write_raw(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def method_factories(mcts_sims: list[int], include_random: bool):
    factories = []
    if include_random:
        factories.append(("random", lambda bn, b, s: RandomAgent(bn, b, seed=s)))
    factories.append(
        (
            "static_ig",
            lambda bn, b, s: StaticIGAgent(bn, b, seed=s),
        )
    )
    factories.append(
        (
            "oracle_cmi_greedy_voi",
            lambda bn, b, s: GreedyVOIAgent(bn, b, seed=s),
        )
    )
    for sims in mcts_sims:
        factories.append(
            (
                f"mcts_voi_sims_{sims}",
                lambda bn, b, s, _sims=sims: MCTSAgent(
                    bn,
                    b,
                    seed=s,
                    n_simulations=_sims,
                ),
            )
        )
    return factories


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benches",
        default="r4_parity,pair_d3,pair_d4,deep_chain_n6,strong_confounded,child",
        help="Comma-separated benchmark names from the CPU or expanded suite.",
    )
    parser.add_argument("--eval-seeds", type=int, default=5)
    parser.add_argument("--eval-trials", type=int, default=300)
    parser.add_argument(
        "--mcts-sims",
        default="20,100",
        help="Comma-separated MCTS simulation budgets to evaluate.",
    )
    parser.add_argument(
        "--oracle-benches",
        default="pair_d3,pair_d4,deep_chain_n6,strong_confounded",
        help=(
            "Comma-separated benchmarks for exact Oracle. Use 'auto' to follow "
            "BENCHES[*]['oracle']; use '' to disable."
        ),
    )
    parser.add_argument(
        "--include-random",
        action="store_true",
        help="Include random sanity baseline in the long table.",
    )
    parser.add_argument(
        "--saci-results",
        default="results/saci_phi/saci_phi_robust_1000.csv",
        help="Existing SACI-Phi result CSV to join against.",
    )
    parser.add_argument(
        "--out-raw",
        default="results/saci_phi/saci_phi_external_baselines_raw.csv",
    )
    parser.add_argument(
        "--out-summary",
        default="results/saci_phi/saci_phi_external_baselines_summary.csv",
    )
    args = parser.parse_args()

    benches = parse_csv(args.benches)
    mcts_sims = parse_int_csv(args.mcts_sims)
    raw_path = _REPO / args.out_raw
    summary_path = _REPO / args.out_summary
    if args.oracle_benches == "auto":
        oracle_benches = set()
        for name in set(BENCHES) | set(get_expanded_specs()):
            try:
                cfg = get_bench_cfg(name)
            except KeyError:
                continue
            if bool(cfg.get("oracle", False)):
                oracle_benches.add(name)
    else:
        oracle_benches = set(parse_csv(args.oracle_benches))

    rows = []
    for bench in benches:
        cfg = get_bench_cfg(bench)
        bn_factory = cfg["factory"]
        budget = int(cfg["budget"])
        eval_seed = int(cfg["eval_seed"])
        bn0 = bn_factory()
        print(
            f"\n=== {bench} | budget={budget} | obs={len(bn0.observable)} "
            f"| K={bn0.K} | trials={args.eval_trials} x seeds={args.eval_seeds} ===",
            flush=True,
        )

        factories = method_factories(mcts_sims, include_random=args.include_random)
        if bench in oracle_benches:
            factories.append(
                ("exact_nonmyopic_oracle", lambda bn, b, s: OracleAgent(bn, b, seed=s))
            )

        for method, factory in factories:
            for seed_idx in range(args.eval_seeds):
                seed_base = eval_seed + seed_idx * 100_000
                t0 = time.time()
                acc, q = evaluate(
                    factory,
                    bn_factory,
                    args.eval_trials,
                    budget,
                    seed_base,
                )
                elapsed = time.time() - t0
                row = dict(
                    benchmark=bench,
                    method=method,
                    eval_seed_idx=seed_idx,
                    eval_seed_base=seed_base,
                    accuracy=acc,
                    avg_queries=q,
                    eval_seconds=elapsed,
                    budget=budget,
                    eval_trials=args.eval_trials,
                )
                rows.append(row)
                print(
                    f"  {method:24s} seed={seed_idx} "
                    f"acc={acc:.3f} q={q:.2f} eval={elapsed:.1f}s",
                    flush=True,
                )
                write_raw(rows, raw_path)
                print(f"  partial raw saved -> {raw_path}", flush=True)

    raw = pd.DataFrame(rows)
    write_raw(rows, raw_path)

    summary = summarize_long(raw)
    joined = summarize_with_saci(summary, _REPO / args.saci_results)
    joined.to_csv(summary_path, index=False)

    cols = [
        "benchmark",
        "method",
        "accuracy_mean",
        "accuracy_ci95",
        "saci_phi_mean",
        "saci_phi_ci95",
        "saci_phi_minus_baseline",
    ]
    cols = [c for c in cols if c in joined.columns]
    print("\nSummary:")
    print(joined[cols].to_string(index=False))
    print(f"\nSaved raw -> {raw_path}", flush=True)
    print(f"Saved summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
