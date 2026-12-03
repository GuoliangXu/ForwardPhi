# ForwardPhi

Code for [Forward Shapley Scoring for Non-Myopic Active Feature Acquisition](https://neurips.cc/virtual/2026/poster/149516), Guoliang Xu, NeurIPS 2026.

Greedy acquisition asks which measurement tells us the most **now**. Forward Shapley scores a measurement by how much it contributes alongside other measurements that still fit the budget. Both methods reveal one value at a time and score the remaining options again after each observation.

## Try a small experiment

The standalone example generates its own data. It compares the Forward Shapley residual scorer, exact one-step Greedy and random acquisition on a paired-evidence task with three decoys.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/run_scm_smoke.py --benchmarks pair_d3 --trials 10 --seeds 0
```

The script prints accuracy for each method. Ten cases are enough to check the installation, not to estimate the performance gap. Use `--help` for seed, trial and CSV output options. The CLI and Python package keep the original implementation name, `forward_saci`.

## What's here

- [Scoring](src/forward_saci/scoring.py): one-step information gain, Shapley values and the budget-limited residual scorer.
- [Acquisition loop](src/forward_saci/agents.py): score the remaining measurements, reveal one value, and repeat.
- [Synthetic tasks](src/forward_saci/synthetic.py): noisy R4 parity, paired-evidence tasks and controls.
- [CUBE-NM overlay](afabench_overlay/): the known-model Monte Carlo scorer and optional actor for use with [AFABench](https://github.com/Linusaronsson/AFA-Benchmark). The overlay requires a separate AFABench installation and benchmark bundles.

This initial release covers the standalone synthetic probes and the known-model CUBE-NM integration. It does not include the fitted-GMM comparison or the five real-data experiments from the final paper.

The original project code is [MIT licensed](LICENSE). External software and data remain subject to their own licenses.
