# ForwardPhi

Code for [Forward Shapley Scoring for Non-Myopic Active Feature Acquisition](https://neurips.cc/virtual/2026/poster/149516), Guoliang Xu, NeurIPS 2026.

Greedy acquisition asks which measurement tells us the most **now**. Forward Shapley scores a measurement by how much it contributes alongside other measurements that still fit the budget. Both methods reveal one value at a time and score the remaining options again after each observation.

## Try a small experiment

The example generates a task with two features that are informative together and three weakly informative decoys. It compares a simplified ForwardPhi scorer with exact one-step Greedy and random acquisition.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/run_scm_smoke.py --benchmarks pair_d3 --trials 10 --seeds 0
```

The script prints accuracy for each method. Ten cases check the installation. Use `--help` for seed, trial and CSV options. The example adds the clipped Shapley residual directly to one-step information gain. The paper's SCM/BN experiments also weight that residual by the fraction of information supplied jointly (Appendix L). Use this example to follow how queries are chosen, not to reproduce the main SCM/BN table. The Python import and CLI method name remain `forward_saci`.

## What's here

- [Scoring](src/forward_saci/scoring.py): one-step information gain, Shapley values and the budget-limited residual scorer.
- [Acquisition loop](src/forward_saci/agents.py): score the remaining measurements, reveal one value, and repeat.
- [Synthetic tasks](src/forward_saci/synthetic.py): noisy R4 parity, paired-evidence tasks and controls.
- [Reproduce the known-model CUBE-NM result](afabench_overlay/README.md): generate the test split and run the context-retained Monte Carlo scorer from Table 2. This uses a separate AFABench installation.

This initial release covers the standalone synthetic probes and the known-model CUBE-NM integration. It does not include the fitted-GMM comparison or the five real-data experiments from the final paper.

The original project code is [MIT licensed](LICENSE). External software and data remain subject to their own licenses.
