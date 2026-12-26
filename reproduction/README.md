# Reproducing the experiments

Choose the command that fits your goal:

* **Check the numbers:** `tables.py` recomputes statistics from the small CSVs in
  [records](records/). No benchmark downloads or training are needed.
* **Run acquisition:** the programs under [experiments](experiments/) generate new
  results. The input data, sampling protocols and interpretation of the outputs
  are described below. New runs do not replace the archived measurements.
* **Run CUBE-NM:** see the [AFABench instructions](../afabench_overlay/README.md).

The installed `forwardphi` package evaluates the exact rule for small sets.
The separate [experimental code](src/saci/) uses sampled completions, predictive
draws and, in the discrete experiments, a gated residual. Some internal names
retain `saci` so they match the column names in the experiment records.

## Setup

From the repository root, use Python 3.11 and a new virtual environment:

```bash
cd reproduction
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export LOKY_MAX_CPU_COUNT=1 NUMEXPR_NUM_THREADS=1
python tables.py
python -m unittest discover -s tests
```

For the table step alone, NumPy, pandas and SciPy suffice. Run the commands
below from this directory. Give each new experiment a separate output directory.
The public networks use pgmpy's example models. No individual patient records,
test cases, student answers, trained weights or credentials are included.

## Reading the tables

Each generated CSV in `outputs/tables` uses the corresponding table number in
the 34-table manuscript. Split tables use suffixes. We keep one row per method
or setting instead of typesetting side-by-side columns. A `_ci95` column is
the half-width, not the standard deviation. We use Student's t across runs,
except for the normal intervals in Tables 8 and 21. Paired intervals use the
within-seed differences. The output keeps more digits than the paper.

| Tables | Inputs and calculation |
| --- | --- |
| 1, 2, 10, 11 | CUBE-NM seed results. The official baselines are archived point estimates, not five-run means. |
| 3, 7, 9 | Scorer and actor runs use different candidate rules. The reference for the proxy ablations is the proxy scorer. The recorded `immediate` rule uses a class-separation proxy, not exact CMI. |
| 4, 17, 18 | Direct scoring, separately trained policies and the [adapter runs](#adapter-seeds). Table 4 uses exact public-network synergy. |
| 5, 22, 27 | Matched per-seed real-data scores. Bank uses AUROC; all other rows use accuracy. Table 22 uses the TAN protocol. |
| 6, 12 | Direct R4 and CUBE trajectories, and archived CUBE reference conditions. The label-informed reference is diagnostic only. |
| 8 | Both methods use the same 100 cases per task. Intervals describe scoring variability across seeds. |
| 13, 16, 21 | Hindsight policy experiments. The B=6 Greedy row of Table 21 is taken from the saved summary because its individual runs are missing. |
| 14, 15 | Exact public BN comparisons and per-variable credit. The MC-16 values are the earlier estimates, not the values used in Table 4. |
| 19, 23 | Recorded wall-clock measurements, including trained-policy means in 19a. Timing depends on hardware and caching. |
| 20 | SAF counts across 99 answers. The Shapley rows evaluate trained policies. MCTS uses 10 simulations per query. |
| 24, 25, 26 | Validation likelihoods, paired learned-model comparisons and model-selection runs. |
| 28, 29 | Matched oracle and fitted TAN results, then a separate posterior approximation check. |
| 30, 31 | Reused full-pool scores for the width sweep, then separate end-to-end Gas Sensor policies. |
| 32, 33, 34 | Hard feature costs, stopping thresholds and paired differences in accuracy, queries and net utility. |

The scripts do not infer missing trials from rounded table entries. Tables 2,
12, 14, 15, 19, 20 and 21 include archived summaries or exact diagnostics as
noted above. Regenerating the CSVs does not rerun external baseline training.

## Synthetic tasks and public networks

[Binary networks](src/saci/envs/synthetic_bn.py) define the paired evidence,
chain and confounded tasks. [Categorical networks](src/saci/envs/categorical_bn.py)
include R4. The [pgmpy adapter](src/saci/envs/pgmpy_adapter.py) loads public
networks. Cases are generated locally. The acquisition rule receives the
observations it has already requested, not the unseen values.

```bash
python -m experiments.exact --public
python -m experiments.max_utility --out outputs/completion.csv
python -m experiments.r4_steps
python -m experiments.policies --benches r4_parity,pair_d3,pair_d4,pair_d6,deep_chain_n6,strong_confounded,child,insurance_top12,win95pts_top12 --methods forward_saci_phi,greedy_voi,random --seeds 5 --eval-trials 300 --skip-synergy --out-dir outputs/direct
```

`exact` maximizes the positive difference between a set's mutual information
and the sum of its singleton utilities. It enumerates the specified observable
pools, including the fixed 12-feature subsets for Insurance and Win95pts.
The policy runner has an older optional approximate synergy calculation.
Use `--skip-synergy` there and use `exact` for the paper's diagnostics.

For Table 8, the comparison uses **full-size completions for both methods**.
This reconstruction matches all 60 recorded seed accuracies. One scorer
uses the best sampled set utility; the other adds gated Shapley credit
to singleton information gain. The general direct scorer samples multiple
set sizes. Its command above is a new evaluation, not a bit-for-bit replay
of the original Table 4 jobs. The original per-job flags were not all
preserved. For example, the current defaults gave 0.907 versus the
recorded 0.903 on R4 for seed 0. Use the archived direct runs for the table.

## Adapter seeds

[adapters.py](experiments/adapters.py) implements adaptations of GDFS, XRank,
ACO, SEFA/STEN and DGAFA using the common BN interface. These are not the
original authors' packages. ACO here uses an empirical data oracle.

We generate training and evaluation cases independently. On each synthetic
task we use three training or policy seeds and three evaluation batches
of 300 cases per seed. On each public BN we use two seeds and two batches
of 200 cases per seed. GDFS, XRank and ACO use 3,000 training cases per seed
on synthetic tasks and 2,000 on public BNs when evaluated. SEFA/STEN and
DGAFA use the same evaluation batches without fitting a policy to those
training cases. The direct scorer and the hindsight policy have separate runs.

[adapters.csv](records/adapters.csv) contains one row per evaluation batch.
For each benchmark, all adapters use the same case seeds for a given
training or policy seed and evaluation batch. The `case_seed_start` column
is the first case seed. The next `eval_trials - 1` seeds are consecutive.
The 47 method and task combinations cover 323 batches and 88,900 policy
trajectories. The descriptive t intervals in Tables 4, 17 and 18 use the
nine or four batch accuracies per row. Batches for a fitted policy share
one training run. The tables round accuracy to three decimals, rounding
an exact midpoint up (e.g. 0.8475 becomes 0.848).

```bash
python -m experiments.adapters --benches r4_parity,pair_d3,pair_d4,deep_chain_n6,strong_confounded --methods gdfs_learned_cmi,xrank_style,aco_empirical_oracle,sefa_stochastic,dgafa_distribution --out-raw outputs/core_runs.csv --out-summary outputs/core.csv
python -m experiments.adapters --benches pair_d6 --methods xrank_style,sefa_stochastic --out-raw outputs/d6_runs.csv --out-summary outputs/d6.csv
python -m experiments.adapters --benches child,insurance_top12,alarm_top12,win95pts_top12,hailfinder_top12 --methods xrank_style,aco_empirical_oracle,sefa_stochastic,dgafa_distribution --train-samples 2000 --train-seeds 2 --eval-seeds 2 --eval-trials 200 --out-raw outputs/bn_runs.csv --out-summary outputs/bn.csv
```

Use the default schedule for these tables. The earlier release at `f60ea53`
reused some training seeds during evaluation. Its schedule is available
only for auditing via `--legacy-seeds` (formerly `--paper-seeds`).
The table script accepts only records marked `disjoint`.
For the adapter columns in Table 19A, we ran the following timing command
separately, one method at a time:

```bash
python -m experiments.diagnostics --methods gdfs_learned_cmi,xrank_style,aco_empirical_oracle --lit-train-seeds 3 --eval-seeds 3 --eval-trials 300 --lit-train-samples 3000 --out-dir outputs/adapter_timing
```

## Trained policies, timing and costs

```bash
python -m experiments.policies --benches r4_parity,pair_d3,pair_d4,deep_chain_n6,strong_confounded,child --methods saci_phi_interaction_exact,saci_phi_exact,grpo_no_shapley,greedy_voi --seeds 5 --eval-trials 300 --skip-synergy --out-dir outputs/hindsight
python -m experiments.policies --benches r4_parity,pair_d3,pair_d6,pair_d8,deep_chain_n6,multiclass_k6,insurance_top12,win95pts_top12 --methods saci_phi_sampled,grpo_no_shapley,greedy_voi --shapley-permutations 32 --seeds 3 --eval-trials 200 --skip-synergy --out-dir outputs/sampled
python -m experiments.budget_sweep
python -m experiments.sample_efficiency
python -m experiments.diagnostics --out-dir outputs/timing
python -m experiments.credit_scaling --benches insurance,win95pts --samples 6 --out-dir outputs/scaling
python -m experiments.credit_scaling --benches diabetes --budgets 4,8 --permutations 16 --out-dir outputs/diabetes
python -m experiments.learned_bn
python -m experiments.particles
python -m experiments.nonuniform_cost
python -m experiments.stopping --benchmarks r4,child --cost-thresholds 0,0.005,0.01,0.05
```

## UCI data

Download and unpack the datasets under `data/uci/`. Use the files below,
not similarly named variants. Each source is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Source | Relative path |
| --- | --- |
| [Cardiotocography, Campos and Bernardes (2000)](https://doi.org/10.24432/C51S4N) | `cardiotocography/CTG.xls` |
| [Bank Marketing, Moro et al. (2014)](https://doi.org/10.24432/C5K306) | `bank_marketing/bank/bank-full.csv` |
| [Chronic Kidney Disease, Rubini et al. (2015)](https://doi.org/10.24432/C5G020) | `ckd_zip/Chronic_Kidney_Disease/chronic_kidney_disease_full.arff` |
| [Spambase, Hopkins et al. (1999)](https://doi.org/10.24432/C53G6X) | `spambase/spambase.data` and `spambase/spambase.names` |
| [Gas Sensor Array Drift, Vergara (2012)](https://doi.org/10.24432/C5RP6W) | `gas_sensor_array_drift/Dataset/batch1.dat` through `batch10.dat` |

```bash
python -m experiments.tabular --datasets ckd,ctgs,spambase --budgets 3,5 --eval-trials 300 --out-dir outputs/tan35
python -m experiments.tabular --datasets ckd,ctgs,spambase --budgets 7 --eval-trials 100 --out-dir outputs/tan7
python -m experiments.tabular --datasets gas_sensor_drift --budgets 3 --eval-trials 100 --forward-candidate-top-k 0 --out-dir outputs/gas_full
python -m experiments.tabular --datasets gas_sensor_drift --budgets 3 --eval-trials 100 --forward-candidate-top-k 6 --out-dir outputs/gas_six
python -m experiments.continuous --datasets ctg --methods forward_phi_residual,greedy_voi --model knn --seeds 5 --eval-trials 319 --posterior-neighbors 20 --density-neighbors 20 --max-completion-sets 8 --shapley-samples 8 --output-dir outputs/ctg
python -m experiments.continuous --datasets bank --methods forward_phi_residual,greedy_voi --model knn --seeds 5 --eval-trials 200 --posterior-neighbors 20 --density-neighbors 20 --max-completion-sets 8 --shapley-samples 8 --output-dir outputs/bank
python -m experiments.screening --dataset gas_sensor_drift --budget 3 --output-dir outputs/screen3
python -m experiments.screening --dataset gas_sensor_drift --budget 5 --output-dir outputs/screen5
```

The Gas screening runs reset the cache for every trajectory and include
the cost of the width diagnostics. The separate tabular evaluation reuses
the cache and samples completions with different seeds. The two experiments
use the same held-out cases. Keep locally generated files private.
