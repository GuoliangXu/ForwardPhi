# CUBE-NM: Table 2

This example runs the known-model ForwardPhi scorer on AFABench's noisy CUBE-NM test set. The first row of Table 2 uses a budget of five queries. At each step it ranks candidates by one-step information gain, retains the context action in the six-action shortlist and scores candidates by raw Monte Carlo Shapley credit (16 predecessor sets, 128 predictive samples). Prediction uses the known model's posterior. The learned-GMM result is a separate experiment.

## Run from a clean checkout

Start in the root of **ForwardPhi**. The upstream revision below uses Python 3.12.10 and `uv`. Use a fresh checkout so the overlay does not overwrite other experiments.

```bash
git clone https://github.com/MachineLearning-DecisionMaking/AFABench.git AFABench
git -C AFABench checkout --detach a07c8a3b6bf2527f66853e87b1929396e08e0501
cp -R afabench_overlay/afabench afabench_overlay/scripts afabench_overlay/extra afabench_overlay/test AFABench/
cd AFABench
uv sync --locked --no-dev
source .venv/bin/activate
```

Generate the 600/200/200 split with AFABench's own generator. Only the 200 test cases are used below; the known-model scorer does not train on them.

```bash
python -m scripts.dataset_generation.generate_dataset dataset=cube_nm \
  'instance_indices=[0]' 'seeds=[42]' save_path=outputs/cube_nm
python -m scripts.eval.forwardphi_table2 outputs/cube_nm/0/test.bundle
```

The second command evaluates scoring seeds 42 through 46 and reports mean accuracy and a 95% interval across seeds. On the paper split the reported per-seed accuracies are 0.645, 0.665, 0.650, 0.680 and 0.665 (mean 0.661, interval half-width 0.017).

For a quick installation check, append `--cases 2 --seeds 42` to the evaluation command. This takes the first two test cases and must not be compared with the 200-case result. On macOS, if the locked SciPy wheel fails to import `_spropack`, we also tested the dataset generator with SciPy 1.17.1. Install it only in this benchmark environment with `uv pip install scipy==1.17.1` before retrying.

## Other variants

The existing Hydra training configs keep their original defaults: `score_variant=forward` selects the legacy proxy heuristic, **not** the paper's raw MC scorer. The Table 2 entry point sets the paper parameters explicitly. `saci_phi_cube_nm_rl.py` trains the optional actor; it is not used for the Table 2 command above.

Keep generated bundles, score caches and logs local. New checkpoints omit machine-local paths. Score caches use digests instead of raw observations as keys, but the files still contain model outputs. Existing cache files from earlier versions can contain observed values; do not publish them.
