# Expressive AlphaGenome edge gates: one-seed screen

Student and teacher seed 123460. Historical treated cells, current control QC, expanded 1,703 FIT / 82 TUNE / 272 HOLD. No ensemble. No production promotion.

| Model | TUNE PD | HOLD PD | HOLD change vs saved full graph |
|---|---:|---:|---:|
| Saved full heterogeneous graph |0.662507760|0.618852720|—|
|Flat binding profile + assay availability|0.662535862|0.618835985|-0.000016735|
|Correct TF binding profiles|0.662567342|0.618823836|-0.000028885|
|Wrong-TF binding profiles|0.662561770|0.618867541|+0.000014821|

Correct AG minus flat: TUNE +0.000031480; HOLD -0.000012150. Correct AG minus wrong-TF: TUNE +0.000005572; HOLD -0.000043705.

All three new arms are effectively score-neutral in this screen. Correct TF matching does not outperform the wrong-TF control. The stronger gates are active, but these results do not establish useful TF-specific predictive information from reweighting the existing promoter-based GRN. Topology expansion and distal regulatory evidence were not tested.

This is a single student seed. The existing three-seed full-graph HOLD mean 0.620143437 is unchanged.

## Construction and scope

Each covered TF–target edge receives a shared 51→32→1 SiLU model. Inputs retain 16 promoter bins for each of three recorded assay contexts plus three availability indicators. The edge multiplier is 2·sigmoid(logit), permitting suppression and amplification. The output layer starts at zero, giving multiplier 1. Missing tracks remain neutral. Both traversal directions use the same TF–target evidence. Curated signs, topology, GenePT, KNN, teacher, scorer, loss, schedule and readout are unchanged.

Flat means zero standardized binding coordinates with real assay availability retained. Wrong-TF rotates complete regulator assay bundles using the pinned permutation; targets and covered edges stay fixed. All three arms have equal nominal capacity, while the flat arm deliberately lacks varying binding information.

## Logged initialization and optimization

Initial full-weight hashes match across arms: True. Training-stream hashes match: True. Largest total gradient norm: 0.509709; clipped steps: 0.

| Arm | Final gate min | Mean | Max | Fraction suppressed | Input gradient RMS |
|---|---:|---:|---:|---:|---:|
|ag_flat|1.090677|1.112121|1.130698|0.0000|2.1034e-07|
|ag_profile|0.326276|1.154199|1.806689|0.1701|3.50719e-07|
|ag_shuffled|0.134931|1.128951|1.594079|0.2049|3.09658e-07|

The raw AlphaGenome model is frozen. Feature gradients measure sensitivity. Relative parameter gradients, per-loss contributions, gate saturation, first nonzero gradients, error profiles and checkpoint hashes are recorded in analysis.json and the archived training artifacts.

No test suite, standalone preflight, checkpoint replay or extra remote readback was run, as requested. Runtime training guards were retained.

## Artifacts

Training code: 552a68d45b3037fb08c001856c627ae859c357c7.
Run: https://github.com/pvd232/rico-rebuild/actions/runs/36663111887.
Viper snapshot: c815cd21a2be9ab59f6b17d739b2666ceb78c80ecfdc2206f9f732b122fcf1b9.
Logical prefix: experiments/direct_mil_ag_edge_profile/36663111887/.

Each arm has s123460/model.pt, predictions, gradient logs and error profiles. Shared assets include ag_edge_profiles.npz, its normalization/provenance receipt, and the original graph inputs. See [analysis.json](../../../../archive/reports/direct_mil_gap/ag_edge_profile/analysis.json) and [PROTOCOL.md](PROTOCOL.md).
