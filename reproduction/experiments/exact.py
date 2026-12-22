"""Exact budgeted synergy (Tables 4, 14) and expected Shapley credit (Table 15)."""

import argparse
import csv
from functools import lru_cache
from itertools import combinations
from math import comb
from pathlib import Path

from experiments.policies import build_specs
from experiments.synthetic_synergy import expected_utility_for_set
from experiments.learned_synergy import compute_model_synergy

SETS = {
    "r4_parity": ("F_0_0", "F_0_1", "F_1_1", "F_1_2"),
    "pair_d3": ("H1", "H2"),
    "pair_d4": ("H1", "H2"),
    "deep_chain_n6": ("X5", "X6"),
    "strong_confounded": ("X0", "X1"),
}


def credit_rows(name, bn, actions):
    @lru_cache(None)
    def utility(subset):
        return expected_utility_for_set(bn, tuple(sorted(subset)))

    n = len(actions)
    total = utility(frozenset(actions))
    for action in actions:
        raw = 0.0
        others = [v for v in actions if v != action]
        for k in range(n):
            for predecessor in combinations(others, k):
                p = frozenset(predecessor)
                raw += (utility(p | {action}) - utility(p)) / (n * comb(n - 1, k))
        yield dict(
            benchmark=name,
            action=action,
            set_utility=total,
            raw=raw,
            residual=max(0.0, raw - utility(frozenset([action]))),
        )


def synergy(name, spec):
    model = spec.factory()
    if name in {"child", "insurance_top12", "win95pts_top12"}:
        # Compute both pools exactly. A maximum of noisy estimates is biased.
        def on_pool(k):
            return compute_model_synergy(
                bn=model,
                budgets=[spec.budget],
                top_k=k,
                source="oracle",
                benchmark=name,
                seed=0,
            )[0]["max_synergy"]

        return on_pool(len(model.observable)), on_pool(8)
    features = sorted(model.observable)

    def value(cols):
        return expected_utility_for_set(model, cols)

    single = {x: value((x,)) for x in features}
    best = max(
        value(S) - sum(single[x] for x in S)
        for size in range(2, spec.budget + 1)
        for S in combinations(features, size)
    )
    return max(best, 0.0), None


def save(path, rows):
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/exact"))
    parser.add_argument(
        "--public",
        action="store_true",
        help="Also enumerate the public BN subsets using pgmpy.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    specs = build_specs()
    credits = [
        r
        for name, actions in SETS.items()
        for r in credit_rows(name, specs[name].factory(), actions)
    ]
    save(args.out_dir / "credit.csv", credits)
    names = [*SETS, "pair_d6"]
    if args.public:
        names += ["child", "insurance_top12", "win95pts_top12"]
    rows = []
    for name in names:
        score, top8 = synergy(name, specs[name])
        print(f"{name}: {score:.8f} bits", flush=True)
        rows.append(
            dict(
                benchmark=name,
                budget=specs[name].budget,
                max_synergy=score,
                exact_top8=top8,
            )
        )
    save(args.out_dir / "synergy.csv", rows)


if __name__ == "__main__":
    main()
