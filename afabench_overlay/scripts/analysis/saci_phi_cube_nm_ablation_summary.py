from __future__ import annotations

import argparse
import ast
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path


def _parse_prev(value: str) -> tuple[int, ...]:
    if value in {"", "null", "None"}:
        return ()
    parsed = ast.literal_eval(value)
    return tuple(int(x) for x in parsed)


EpisodeKey = tuple[int, int]


def _read_eval(path: Path) -> dict[EpisodeKey, dict[str, object]]:
    rows: dict[EpisodeKey, dict[str, object]] = {}
    by_idx: dict[EpisodeKey, list[int]] = defaultdict(list)
    pred: dict[EpisodeKey, int] = {}
    true: dict[EpisodeKey, int] = {}
    batch_id = -1
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            prev = _parse_prev(row["prev_selections_performed"])
            if not prev and int(row["idx"]) == 0:
                batch_id += 1
            idx = (batch_id, int(row["idx"]))
            action = int(row["action_performed"])
            by_idx[idx].append(action)
            pred[idx] = int(row["builtin_predicted_class"])
            true[idx] = int(row["true_class"])
    for idx, actions in by_idx.items():
        rows[idx] = {
            "trajectory": tuple(actions),
            "pred": pred[idx],
            "true": true[idx],
            "correct": int(pred[idx] == true[idx]),
        }
    return rows


def _context_first_rate(rows: dict[EpisodeKey, dict[str, object]]) -> float:
    if not rows:
        return float("nan")
    return sum(
        1 for row in rows.values() if next(iter(row["trajectory"])) == 1
    ) / len(rows)


def _block_consistency_rate(
    rows: dict[EpisodeKey, dict[str, object]],
    *,
    block_size: int,
) -> float:
    if not rows:
        return float("nan")
    ok = 0
    for row in rows.values():
        actions = [a for a in tuple(row["trajectory"]) if a > 1]
        blocks = {(a - 2) // block_size for a in actions}
        ok += int(len(blocks) <= 1)
    return ok / len(rows)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = _mean(values)
    return math.sqrt(sum((v - mu) ** 2 for v in values) / (len(values) - 1))


def _ci95(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    # Five runs use Student's t with four degrees of freedom; others use a normal approximation.
    tcrit = 2.776 if len(values) == 5 else 1.96
    return tcrit * _std(values) / math.sqrt(len(values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--reference", default="forward_scorer")
    parser.add_argument("--block-size", type=int, default=10)
    args = parser.parse_args()

    grouped: dict[
        str, list[tuple[int, Path, dict[EpisodeKey, dict[str, object]]]]
    ] = defaultdict(list)
    for path in sorted(args.eval_dir.glob("*_eval.csv")):
        stem = path.stem.removesuffix("_eval")
        variant, seed_text = stem.rsplit("_seed", 1)
        seed = int(seed_text)
        grouped[variant].append((seed, path, _read_eval(path)))

    reference_by_seed = {
        seed: rows for seed, _path, rows in grouped.get(args.reference, [])
    }

    output_rows = []
    for variant, items in sorted(grouped.items()):
        accuracies: list[float] = []
        context_rates: list[float] = []
        block_rates: list[float] = []
        unique_counts: list[float] = []
        agreement_rates: list[float] = []
        deltas: list[float] = []
        per_seed = []
        for seed, _path, rows in sorted(items):
            acc = _mean([float(row["correct"]) for row in rows.values()])
            accuracies.append(acc)
            context_rates.append(_context_first_rate(rows))
            block_rates.append(_block_consistency_rate(rows, block_size=args.block_size))
            trajectories = [tuple(row["trajectory"]) for row in rows.values()]
            unique_counts.append(float(len(Counter(trajectories))))
            ref_rows = reference_by_seed.get(seed)
            if ref_rows is not None:
                shared = sorted(set(rows) & set(ref_rows))
                agreement_rates.append(
                    _mean(
                        [
                            float(rows[idx]["trajectory"] == ref_rows[idx]["trajectory"])
                            for idx in shared
                        ]
                    )
                )
                deltas.append(
                    _mean(
                        [
                            float(rows[idx]["correct"]) - float(ref_rows[idx]["correct"])
                            for idx in shared
                        ]
                    )
                )
            per_seed.append(f"{seed}:{acc:.3f}")
        output_rows.append(
            {
                "variant": variant,
                "n_seeds": len(items),
                "accuracy_mean": f"{_mean(accuracies):.6f}",
                "accuracy_ci95": f"{_ci95(accuracies):.6f}",
                "delta_vs_reference_mean": f"{_mean(deltas):.6f}",
                "delta_vs_reference_ci95": f"{_ci95(deltas):.6f}",
                "context_first_rate": f"{_mean(context_rates):.6f}",
                "block_consistency_rate": f"{_mean(block_rates):.6f}",
                "unique_trajectory_count": f"{_mean(unique_counts):.3f}",
                "trajectory_agreement_with_reference": f"{_mean(agreement_rates):.6f}",
                "per_seed_accuracy": ";".join(per_seed),
            }
        )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(output_rows[0].keys()))
        writer.writeheader()
        writer.writerows(output_rows)


if __name__ == "__main__":
    main()
