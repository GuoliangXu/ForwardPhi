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

## Candidate pools and fitted models

The next commands run from inside AFABench after generating the dataset.
Train the fixed reference classifier before running the diagnostics. It
predicts from acquired features; it does not choose the next action.

```bash
python -m scripts.train.masked_mlp_classifier experiment@_global_=cube_nm train_dataset_path=outputs/cube_nm/0/train.bundle val_dataset_path=outputs/cube_nm/0/val.bundle save_path=outputs/masked_mlp_classifier.bundle components/initializers@initializer=cold components/unmaskers@unmasker=cube_nm seed=42 device=cpu use_wandb=false smoke_test=false
python -m scripts.eval.cube_protocols --output-dir outputs/pools
for k in 32 64 128; do
  python -m scripts.eval.cube_protocols --variants one_step_forced_pool6 --mc-coalitions "$k" --output-dir "outputs/k$k"
done
for m in 32 64; do
  python -m scripts.eval.cube_protocols --variants one_step_forced_pool6 --mc-value-samples "$m" --output-dir "outputs/m$m"
done
python -m scripts.eval.forward_phi_data_driven
python -m scripts.eval.forward_phi_shared_latent_gmm --component-selection validation_feature_log_likelihood --shrinkage 1.0 --score-kind acquisition --output-dir outputs/gmm_forward
python -m scripts.eval.forward_phi_shared_latent_gmm --component-selection validation_feature_log_likelihood --shrinkage 1.0 --score-kind singleton --output-dir outputs/gmm_greedy
for criterion in train_bic train_aic validation_accuracy; do
  python -m scripts.eval.forward_phi_fully_learned_gmm --component-selection "$criterion" --output-dir "outputs/$criterion"
done
```

The first sweep varies predecessor samples with 128 predictive draws. The
second varies predictive draws with 16 predecessors. The retained and blind
shortlists contain six actions. The blind full pool starts with all 51 actions.
The class-conditional mixture fits are separate diagnostics, not the shared
model used in Table 3B. Both acquisition rules use shrinkage 1.0, a
label-independent context emission and validation feature likelihood for
component selection. Test labels are used to measure
accuracy and for the explicitly label-informed diagnostic, not as policy inputs.

For Tables 2 and 7, the official baseline and optional actor rows in
[the recorded results](../reproduction/records/) are separate from these
scorer commands. See the [upstream project](https://github.com/MachineLearning-DecisionMaking/AFABench)
for the original training loops. The external model names
`covert2023` and `gadgil2023` correspond to
[GDFS](https://proceedings.mlr.press/v202/covert23a.html) and
[DIME](https://proceedings.iclr.cc/paper_files/paper/2024/hash/9682490bedc064aba8aac1ab3f703507-Abstract-Conference.html).

## Other variants

The existing Hydra training configs keep their original defaults: `score_variant=forward` selects the legacy proxy heuristic, **not** the paper's raw MC scorer. The Table 2 entry point sets the paper parameters explicitly. `saci_phi_cube_nm_rl.py` trains the optional actor; it is not used for the Table 2 command above.

Keep generated bundles, score caches and logs local. New checkpoints omit machine-local paths. Score caches use digests instead of raw observations as keys, but the files still contain model outputs. Existing cache files from earlier versions can contain observed values; do not publish them.
