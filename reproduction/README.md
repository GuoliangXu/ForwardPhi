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

Each CSV in `outputs/tables` matches a table number in the 31-table paper.
Panels have letter suffixes. The CSVs keep more digits than the paper.
A `_ci95` column gives the half-width of a 95% Student's t interval:
the sample standard deviation divided by the square root of the number
of runs, multiplied by the 97.5th percentile with n - 1 degrees of freedom.
Paired intervals use within-seed differences. For the three-seed study
in Table 14, the brackets give the observed minimum and maximum instead.

| Tables | Inputs and calculation |
| --- | --- |
| 1, 2, 9, 10 | CUBE-NM: five MC seeds (42 to 46) on the same 200 test cases. Table 9 compares MAP and classifier predictions for six sampling settings. Official baselines in Table 2 are single runs. |
| 3, 6, 8 | The proxy-shortlist reference comes from [cube_variants.csv](records/cube_variants.csv). The `immediate` row is a class-separation proxy. The optional actors use the proxy scorer as their reference. |
| 4, 15, 16 | Direct scoring, the separately trained reference in Table 15, and the [adapter runs](#adapter-seeds). |
| 5, 20, 24 | Matched real-data results. Bank uses AUROC; the other datasets use accuracy. Table 20 uses TAN. |
| 7 | Both rules use the same 100 cases per task. The intervals capture variation across five scoring seeds. |
| 11, 14, 19 | Hindsight training. Table 14 covers 14 tasks. For Greedy at B=6 in Table 19 only the [mean and standard error](records/budget_summary_only.csv) survive; the interval uses four degrees of freedom. |
| 12, 13 | Exact synergy in the top-eight and evaluation pools, and credit for fixed feature sets. The original MC estimates are retained only in the archive. |
| 17, 21 | Elapsed time, including the trained-policy timings in 17a and credit estimation in ms per trajectory in 21. |
| 18 | SAF counts across 99 answers. The Shapley rows are trained policies; MCTS uses 10 simulations per query. |
| 22, 23 | Matched learned CUBE-NM scores and class-conditional mixture fits. The separate validation results for Appendix K.1 are in [context.csv](records/context.csv). |
| 25, 26 | Oracle and learned public BNs, followed by the inference sensitivity test. |
| 27, 28 | Shared state scores for width screening and separate end-to-end Gas Sensor trajectories. |
| 29, 30, 31 | Nonuniform costs, stopping thresholds and paired differences in accuracy, query count and net utility. |

For Figure 2, `tables.py` writes `figure_02a.csv` and `figure_02b.csv`.
For Figure 6, the [checkpoint summaries](records/learning_curves.csv)
include the sample standard deviation across five seeds. To plot their
pointwise intervals after running `tables.py`:

```bash
python -m pip install matplotlib==3.10.8
python plot_learning_curves.py outputs/fig_sample_efficiency.pdf
```

Regenerating these summaries does not rerun training. We use the archived
measurements for single runs and do not infer missing trials from rounded
table entries.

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

For Table 7, the comparison uses **full-size completions for both methods**.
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
trajectories. The descriptive t intervals in Tables 4, 15 and 16 use the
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
For the adapter columns in Table 17A, we ran the following timing command
separately, one method at a time:

```bash
python -m experiments.diagnostics --methods gdfs_learned_cmi,xrank_style,aco_empirical_oracle --lit-train-seeds 3 --eval-seeds 3 --eval-trials 300 --lit-train-samples 3000 --out-dir outputs/adapter_timing
```

## Trained policies, timing and costs

```bash
python -m experiments.policies --benches r4_parity,pair_d3,pair_d4,deep_chain_n6,strong_confounded,child --methods saci_phi_interaction_exact,saci_phi_exact,grpo_no_shapley,greedy_voi --seeds 5 --eval-trials 300 --skip-synergy --out-dir outputs/hindsight
python -m experiments.policies --benches r4_parity,pair_d3,pair_d6,pair_d8,deep_chain_n6,deep_chain_n8,strong_confounded,multiclass_k6,asia,child,insurance_top12,alarm_top12,win95pts_top12,hailfinder_top12 --methods saci_phi_sampled,grpo_no_shapley,greedy_voi,random --shapley-permutations 32 --seeds 3 --eval-trials 200 --skip-synergy --out-dir outputs/sampled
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

For the cost experiments, each seed `s` from 0 to 4 gives 300 cases.
Nonuniform costs use case seed `500000 + s`, and adaptive stopping uses
`800000 + s`. For case `i` (counting from zero), every method and threshold
uses acquisition seed `1000000 * s + i`.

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
