"""Check the public records and a small exact game without loading any test cases."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from experiments.adapters import evaluation_start, get_bench_cfg
from experiments.exact import SETS, credit_rows
from experiments.policies import build_specs
from tables import HERE, generate, paired


class ReleaseTests(unittest.TestCase):
    def test_adapter_records(self):
        rows = pd.read_csv(HERE / "records" / "adapters.csv")
        self.assertEqual(rows.groupby(["benchmark", "method"]).ngroups, 47)
        self.assertEqual(len(rows), 323)
        self.assertEqual(rows.eval_trials.sum(), 88900)
        self.assertTrue(rows.schedule.eq("disjoint").all())
        for name, task in rows.groupby("benchmark"):
            base = get_bench_cfg(name)["eval_seed"]
            n = task.train_seed.nunique()
            samples, trials = (3000, 300) if n == 3 else (2000, 200)
            self.assertEqual(set(task.train_samples), {samples})
            self.assertEqual(set(task.eval_trials), {trials})
            expected = {
                (i, j): evaluation_start(
                    base,
                    i,
                    j,
                    train_count=n,
                    train_size=samples,
                    eval_count=n,
                    eval_size=trials,
                )
                for i in range(n)
                for j in range(n)
            }
            for method, data in task.groupby("method"):
                actual = {
                    (r.train_seed, r.eval_seed_idx): r.case_seed_start
                    for r in data.itertuples()
                }
                self.assertEqual(actual, expected, (name, method))
                self.assertEqual(len(data), len(expected))

    def test_disjoint_adapter_seeds(self):
        for count, size, trials in [(3, 3000, 300), (2, 2000, 200)]:
            train = {i * 1_000_000 + j for i in range(count) for j in range(size)}
            seen = set()
            for i in range(count):
                for j in range(count):
                    start = evaluation_start(
                        0,
                        i,
                        j,
                        train_count=count,
                        train_size=size,
                        eval_count=count,
                        eval_size=trials,
                    )
                    test = set(range(start, start + trials))
                    self.assertTrue(train.isdisjoint(test))
                    self.assertTrue(seen.isdisjoint(test))
                    seen.update(test)

    def test_credit_efficiency(self):
        models = build_specs()
        for name, items in SETS.items():
            rows = list(credit_rows(name, models[name].factory(), items))
            self.assertAlmostEqual(sum(r["raw"] for r in rows), rows[0]["set_utility"])
            self.assertTrue(all(r["residual"] >= 0 for r in rows))

    def test_paired_comparison_requires_same_seeds(self):
        results = pd.read_csv(HERE / "records" / "gmm.csv").assign(model="shared")
        with self.assertRaises(ValueError):
            paired(results.iloc[1:], ["model"], ["exact_accuracy"])

    def test_table_coverage(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            generate(HERE / "records", out)
            numbers = {int(p.name[6:8]) for p in out.glob("table_*.csv")}
            self.assertEqual(numbers, set(range(1, 32)))
            for f in out.glob("table_*.csv"):
                self.assertFalse(pd.read_csv(f).empty)
            direct = pd.read_csv(out / "table_04.csv").set_index("benchmark")
            self.assertEqual(len(direct), 9)
            self.assertAlmostEqual(
                direct.loc["r4_parity", "forward_saci_phi"], 0.885, places=3
            )
            held = pd.read_csv(out / "table_03b.csv").set_index("method")
            self.assertAlmostEqual(
                held.loc["paired_difference", "exact_accuracy"], 0.172, places=3
            )
            self.assertEqual(len(pd.read_csv(out / "table_31.csv")), 8)
            mc = pd.read_csv(out / "table_09.csv").set_index(["K", "M"])
            self.assertEqual(len(mc), 6)
            self.assertTrue(mc.n_runs.eq(5).all())
            self.assertAlmostEqual(mc.loc[(16, 128), "external_accuracy"], 0.587)
            self.assertEqual(len(pd.read_csv(out / "figure_02a.csv")), 15)
            self.assertEqual(len(pd.read_csv(out / "figure_02b.csv")), 15)

            lookahead = pd.read_csv(out / "table_07.csv").set_index(
                ["benchmark", "method"]
            )
            for method, width in [
                ("forward_phi_residual", 0.009),
                ("max_utility_completion", 0.025),
            ]:
                self.assertAlmostEqual(
                    lookahead.loc[("r4_parity", method), "accuracy_ci95"],
                    width,
                    places=3,
                )
            trained = (
                pd.read_csv(out / "table_11.csv")
                .query("benchmark == 'r4_parity'")
                .set_index("method")
            )
            budgets = pd.read_csv(out / "table_19.csv").set_index(["budget", "method"])
            self.assertEqual(len(budgets), 12)
            for method in [
                "saci_phi_interaction_exact",
                "grpo_no_shapley",
                "greedy_voi",
            ]:
                self.assertAlmostEqual(
                    budgets.loc[(4, method), "accuracy_ci95"],
                    trained.loc[method, "accuracy_ci95"],
                )
            self.assertAlmostEqual(
                budgets.loc[(6, "greedy_voi"), "accuracy_ci95"], 0.038, places=3
            )

            sampled = pd.read_csv(out / "table_14.csv").set_index("benchmark")
            self.assertEqual(len(sampled), 14)
            self.assertTrue(sampled.n_runs.eq(3).all())
            self.assertTrue(
                sampled.accuracy.between(
                    sampled.minimum - 1e-9, sampled.maximum + 1e-9
                ).all()
            )
            self.assertNotIn("accuracy_ci95", sampled)
            self.assertEqual(sampled.loc["r4_parity", "minimum"], 0.485)
            self.assertEqual(sampled.loc["r4_parity", "maximum"], 0.940)


if __name__ == "__main__":
    unittest.main()
