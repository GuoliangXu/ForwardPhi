# AFABench Overlay

This directory contains the files needed to run Forward-SACI on an external
AFABench checkout.  It is an overlay rather than a vendored copy of AFABench,
so that the benchmark code and license remain governed by the upstream
project.

## Usage

1. Obtain [AFABench](https://github.com/Linusaronsson/AFA-Benchmark) and install its dependencies in a separate environment. The overlay uses Python 3.12's `typing.override`.
2. Copy this overlay into the AFABench checkout, preserving paths:

   ```bash
   cp -R afabench_overlay/afabench AFABench/
   cp -R afabench_overlay/scripts AFABench/
   cp -R afabench_overlay/extra AFABench/
   ```

3. Run the Forward-SACI CUBE-NM scorer through the AFABench bundle interface.
   The exact command depends on the upstream AFABench entrypoint; the copied
   Hydra configs are under
   `extra/conf/scripts/train/saci_phi_cube_nm/`.

The paper distinguishes the known-model Monte Carlo scorer from the learned-GMM experiment. This overlay provides the known-model integration. Its default configuration is not a preset for the final paper's headline row: check the scoring variant, sample counts, context retention and candidate-pool strategy before comparing results.
