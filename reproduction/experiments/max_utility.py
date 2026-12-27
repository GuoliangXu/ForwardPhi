"""Compare two forward scorers on the same evaluation cases."""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from scipy.stats import t

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

from saci.agents.base import BaseAgent  # noqa: E402
from saci.agents.forward_shapley import (  # noqa: E402
    ForwardShapleyVOIAgent,
    _action_residual_for_completion,
)
from saci.algorithms.shapley_grpo import (  # noqa: E402
    EvidenceItem,
    conditional_kl_evidence_utility,
)
from saci.envs.categorical_bn import make_parity_multiclass_bn  # noqa: E402
from saci.envs.synthetic_bn import (  # noqa: E402
    make_deep_chain_bn,
    make_pair_informative_bn,
    make_strong_confounded_bn,
)
from saci.inference.info_gain import expected_info_gain_query  # noqa: E402


# --- Max-utility-of-completion agent --------------------------------------


def _sample_value(bn, variable: str, observations: dict[str, int], rng) -> int:
    probs = np.asarray(bn.evidence_marginal(variable, observations), dtype=float)
    probs = probs / max(float(probs.sum()), 1e-12)
    return int(rng.choice(len(probs), p=probs))


def completion_score(
    bn,
    observations: dict[str, int],
    action: str,
    remaining_budget: int,
    rng,
    *,
    exhaustive_sets_max: int = 64,
    n_rollouts: int = 16,
    measure: Callable = conditional_kl_evidence_utility,
) -> float:
    """Use the same full-size completions for both sides of Table 7.

    Enumerating feature sets still requires sampling their values. The
    maximum is taken over realized scores, not exact expected utilities.
    """
    slots = max(remaining_budget - 1, 0)
    candidates = [
        v for v in sorted(bn.observable) if v not in observations and v != action
    ]

    def future_variable_sets() -> list[tuple[str, ...]] | None:
        if slots <= 0:
            return [tuple()]
        if slots > len(candidates):
            local_slots = len(candidates)
        else:
            local_slots = slots
        n_sets = 0
        for _ in combinations(candidates, local_slots):
            n_sets += 1
            if n_sets > exhaustive_sets_max:
                return None
        return list(combinations(candidates, local_slots))

    def sample_completion_values(
        action_item: EvidenceItem,
        future_vars: tuple[str, ...],
    ) -> list[EvidenceItem]:
        completion = [action_item]
        running_obs = {**observations, action_item[0]: action_item[1]}
        for var in future_vars:
            value = _sample_value(bn, var, running_obs, rng)
            completion.append((var, value))
            running_obs[var] = value
        return completion

    fixed_sets = future_variable_sets()
    value_probs = np.asarray(bn.evidence_marginal(action, observations), dtype=float)
    value_probs = value_probs / max(float(value_probs.sum()), 1e-12)

    if fixed_sets is not None:
        weighted = []
        for value, p_value in enumerate(value_probs):
            if p_value <= 1e-12:
                continue
            completion_utils = []
            for future_vars in fixed_sets:
                completion = sample_completion_values((action, int(value)), future_vars)
                completion_utils.append(measure(bn, observations, tuple(completion)))
            if completion_utils:
                weighted.append(float(p_value) * max(completion_utils))
        return float(sum(weighted))

    n = max(int(n_rollouts), 1)
    scores = []
    for _ in range(n):
        value = int(rng.choice(len(value_probs), p=value_probs))
        if slots > 0:
            future_vars = tuple(
                rng.choice(
                    candidates,
                    size=min(slots, len(candidates)),
                    replace=False,
                ).tolist()
            )
        else:
            future_vars = tuple()
        completion = sample_completion_values((action, value), future_vars)
        scores.append(measure(bn, observations, tuple(completion)))
    if not scores:
        return 0.0
    return float(max(scores))


class FixedHorizonForward(ForwardShapleyVOIAgent):
    """Add gated credit to one-step CMI, using only full-size completions."""

    def _forward_residual_score(self, observations, action, remaining_budget):
        return completion_score(
            self.bn,
            observations,
            action,
            remaining_budget,
            self.rng,
            exhaustive_sets_max=self.exhaustive_sets_max,
            n_rollouts=self.n_rollouts,
            measure=_action_residual_for_completion,
        )


class MaxUtilityCompletionAgent(BaseAgent):
    """Scorer: pick action whose best budget-feasible completion has highest utility.

    No Shapley aggregation; otherwise matches Forward-Phi's value-marginalization
    and completion-sampling protocol.
    """

    name = "max_utility_completion"

    def __init__(
        self,
        bn,
        budget: int,
        seed: int = 0,
        n_rollouts: int = 16,
        exhaustive_sets_max: int = 64,
        candidate_top_k: Optional[int] = None,
    ):
        super().__init__(bn, budget, seed)
        self.n_rollouts = int(n_rollouts)
        self.exhaustive_sets_max = int(exhaustive_sets_max)
        self.candidate_top_k = candidate_top_k

    def select_query(
        self,
        observations: dict[str, int],
        remaining_budget: int,
    ) -> Optional[str]:
        candidates = [v for v in sorted(self.bn.observable) if v not in observations]
        if not candidates:
            return None
        if self.candidate_top_k is not None and self.candidate_top_k > 0:
            candidates = sorted(
                candidates,
                key=lambda v: float(expected_info_gain_query(self.bn, observations, v)),
                reverse=True,
            )[: self.candidate_top_k]

        best = None
        best_score = -float("inf")
        for var in candidates:
            score = completion_score(
                self.bn,
                observations,
                var,
                remaining_budget,
                self.rng,
                exhaustive_sets_max=self.exhaustive_sets_max,
                n_rollouts=self.n_rollouts,
            )
            if score > best_score:
                best = var
                best_score = score
        return best


# --- Bench definitions ----------------------------------------------------


@dataclass(frozen=True)
class BenchSpec:
    name: str
    factory: Callable
    budget: int


BENCHES: list[BenchSpec] = [
    BenchSpec(
        name="r4_parity",
        factory=lambda: make_parity_multiclass_bn(
            n_classes=4,
            n_parity_groups=2,
            parity_size=3,
            n_decoys=4,
            parity_signal=0.95,
            decoy_signal=0.55,
        ),
        budget=4,
    ),
    BenchSpec(
        name="pair_d3",
        factory=lambda: make_pair_informative_bn(n_decoys=3),
        budget=3,
    ),
    BenchSpec(
        name="pair_d4",
        factory=lambda: make_pair_informative_bn(n_decoys=4),
        budget=3,
    ),
    BenchSpec(
        name="pair_d6",
        factory=lambda: make_pair_informative_bn(n_decoys=6),
        budget=3,
    ),
    BenchSpec(
        name="deep_chain_n6",
        factory=lambda: make_deep_chain_bn(n_chain=6, signal=0.65),
        budget=3,
    ),
    BenchSpec(
        name="strong_confounded",
        factory=lambda: make_strong_confounded_bn(
            n_spurious=3,
            n_true_causes=3,
            confound_strength=0.85,
        ),
        budget=3,
    ),
]


def evaluate_agent(agent_factory, bench: BenchSpec, n_trials: int, seed: int) -> float:
    bn = bench.factory()
    agent = agent_factory(bn, bench.budget, seed)
    correct = 0
    for _ in range(n_trials):
        case = bn.sample()
        target_value = case["d"]
        observations: dict[str, int] = {}
        for _ in range(bench.budget):
            query = agent.select_query(observations, bench.budget - len(observations))
            if query is None:
                break
            observations[query] = case[query]
        post = bn.posterior(observations)
        pred = int(np.argmax(post))
        if pred == int(target_value):
            correct += 1
    return correct / n_trials


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=str, default="0,1,2,3,4")
    p.add_argument("--trials", type=int, default=100)
    p.add_argument("--n_rollouts", type=int, default=16)
    p.add_argument("--out", type=str, default="results/max_utility_ablation.csv")
    args = p.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]

    rows = []
    for bench in BENCHES:
        print(f"=== {bench.name} (B={bench.budget}) ===", flush=True)
        for method, factory in [
            (
                "forward_phi_residual",
                lambda bn, B, s: FixedHorizonForward(
                    bn,
                    B,
                    seed=s,
                    n_rollouts=args.n_rollouts,
                ),
            ),
            (
                "max_utility_completion",
                lambda bn, B, s: MaxUtilityCompletionAgent(
                    bn,
                    B,
                    seed=s,
                    n_rollouts=args.n_rollouts,
                ),
            ),
        ]:
            t0 = time.time()
            accs = [evaluate_agent(factory, bench, args.trials, s) for s in seeds]
            mean = float(np.mean(accs))
            sem = (
                float(np.std(accs, ddof=1) / math.sqrt(len(accs)))
                if len(accs) > 1
                else 0.0
            )
            ci95 = t.ppf(0.975, len(accs) - 1) * sem if len(accs) > 1 else np.nan
            elapsed = time.time() - t0
            print(
                f"  {method:28s} acc={mean:.3f} +/- {ci95:.3f}  "
                f"per-seed={['%.3f' % a for a in accs]}  ({elapsed:.1f}s)",
                flush=True,
            )
            rows.append(
                {
                    "benchmark": bench.name,
                    "method": method,
                    "acc_mean": mean,
                    "acc_ci95": ci95,
                    "per_seed": ";".join(f"{a:.3f}" for a in accs),
                    "n_trials": args.trials,
                    "n_seeds": len(seeds),
                    "elapsed_s": round(elapsed, 1),
                }
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import csv

    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
