# ForwardPhi

Exact Forward Shapley feature acquisition scores from Section 3.2 of
[Forward Shapley Scoring for Non-Myopic Active Feature Acquisition](https://neurips.cc/virtual/2026/poster/149516)
(Guoliang Xu, NeurIPS 2026).

Greedy scores a measurement by what it tells us on its own. ForwardPhi
considers sets of measurements that fit the remaining budget. Within each
set, a candidate receives its average marginal contribution over all
orders. Its action score is the highest such credit across feasible sets
containing it, including the singleton set.

## Use

Install with `python -m pip install .` (Python 3.10+, no runtime dependencies).
Supply unmeasured action IDs, the number of queries left, and a function
that returns a set's expected information gain in bits:

```python
from forwardphi import forward_scores

scores = forward_scores(unmeasured_actions, queries_left, expected_information)
if scores:
    next_action = max(scores, key=scores.get)
```

`expected_information(S)` takes a frozenset of action IDs. Compute it from
your model conditioned on what you have already observed: target entropy
now minus expected target entropy after observing S. Average over possible
values; do not give the scorer the hidden values of the current case.
Reveal only the selected action, update the model's conditional belief,
and score again.

## Paper experiments

The [reproduction guide](reproduction/README.md) covers the SCM and Bayesian
network environments, baseline adapters, synergy calculations and table scripts.
The [CUBE-NM guide](afabench_overlay/README.md) uses a separate AFABench checkout.
The experiments have their own dependencies. Installing the core package
does not install them.

To rebuild the statistics from the published runs:

```bash
python -m pip install numpy pandas scipy
python reproduction/tables.py
```

This command reads aggregate and per-run records, not individual examples.
For new comparisons the adapter runner uses disjoint case seeds. See the
[seed protocol](reproduction/README.md#adapter-seeds) before interpreting
the recorded fitted-adapter results.

## Scope

This is an exhaustive reference implementation for small candidate pools.
With an empty completion allowed and residual weight one, the paper's
exact raw and residual forms give the same action score. The sampled
CUBE-NM and gated SCM/BN implementations in the experiments use different
approximations. Their code lives outside the installed package.

Version 0.2 exports `forwardphi.forward_scores`. The experimental
`forward_saci` package from 0.1 is no longer included.

[MIT license](LICENSE)
