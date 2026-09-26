# AdaPert → TxPert → heterogeneous fusion: reproduction campaign

Target: 0.620 mean per-perturbation gene Pearson Delta on the existing RICO 5K benchmark. Paper-native public K562 scores are a separate column and cannot satisfy that target. HOLD is already developmental, not a fresh independent test. No incumbent is overwritten.

First acquire author data/checkpoints and make the released TxPert package import in an isolated Python 3.12 / Torch 2.6 CUDA 12.4 environment. Existing RICO Python environments and completed artifacts remain untouched. Initial downloaded author data and checkpoints total about 0.97 GB; no cross-cell-line archive is requested.

Execution order: AdaPert complete end-to-end predictor reconstruction; TxPert released checkpoint evaluation and full-predictor training; then sparse-selector/heterogeneous-encoder fusion. No frozen MIL teacher, donor mixture, or frozen response decoder is imposed on any reproduction. The native checkpoint is never represented as a fair RICO HOLD model until split overlap is checked.

AdaPert status: the July 5 v2 paper and supplied earlier PDF are available; an official implementation/checkpoint has not yet been located in the inspected paper or GitHub searches. Missing sampler gradients, threshold, temperature, dimensions, training hyperparameters and exact split provenance must be stated rather than invented as author settings. A paper-equation implementation is a reconstruction, not a claimed exact reproduction. The v2 appendix describes 4-layer GATv2 skip-cat and a decoder concatenating basal, context and semantic vectors.

TxPert status: official public repository valence-labs/TxPert pinned at 08d82eea86746b044cf7531f4ec8c5f60e1cb73f; Zenodo 15420279 supplies K562 data and checkpoints. Its public GAT configuration and multigraph example are distinct from proprietary-graph configurations. AdaPert Table 1 reports its own TxPert baseline at 0.580; this has not been proven identical to the released checkpoint result.

Research control: held-out perturbations never train models or feature producers. TUNE alone selects checkpoints/configurations; freeze before reporting HOLD. Runtime failures do not become hypothesis failures. Every training run saves resumable model/optimizer/RNG state, exact config and scalar history. Expensive diagnostics follow concrete discrepancy hypotheses, not default full-gradient tracing.

First-stage budget: one principal reconstruction per family, up to two registered small AdaPert sensitivity alternatives for unspecified sampler parameters, and reference evaluation. Cap the first campaign at six L4-hours; promote only from measured validation and report incomplete schedules as such. Three-seed confirmation and independent data checks follow a competitive candidate, not an arbitrary requirement to continue bad candidates.

Sources: https://arxiv.org/html/2602.18885v2 ; https://github.com/valence-labs/TxPert ; https://zenodo.org/records/15420279 .
