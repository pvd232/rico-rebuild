# Interaction112 graph: matched three-seed result

Replacing the separate spectral128 topology with neighbors from the existing
Interaction112 preserves practically the same HOLD score: **0.618466 → 0.618422**
(−0.000044). TUNE improves in all three matched student seeds, averaging
**0.660401 → 0.661141** (+0.000741). This supports simplifying the PPI representation;
it does not establish a predictive gain or statistical equivalence.

| Student seed | Spectral HOLD | Interaction112 HOLD | HOLD difference | TUNE difference |
| --- | ---: | ---: | ---: | ---: |
| 123460 | 0.617001453 | 0.617087521 | +0.000086068 | +0.000867196 |
| 123461 | 0.619910038 | 0.619516381 | −0.000393657 | +0.000841564 |
| 123462 | 0.618486811 | 0.618660999 | +0.000174188 | +0.000513393 |
| Mean | **0.618466101** | **0.618421634** | **−0.000044467** | **+0.000740717** |

These are three independent single-model scores with one fixed teacher 123460;
there is no ensemble. HOLD has been used for development. Seed 123460 passed the
predeclared −0.0002 screening tolerance, so both remaining canonical seeds were
run and reported. No checkpoint, readout, or hyperparameter sweep followed.

## Intervention and controls

Use cosine top4 neighbors from the saved Interaction112, retaining positive
cosine weights raised to 0.35 and the original two-hop learned message passing.
Direct Interaction112 remains in the 176D biological identity. GenePT64 remains
an independent semantic input, with its learned projection applied to unknown
graph nodes; it is gathered at the new node IDs. This trial reuses the existing
Interaction112 geometry; it does not fit a new spectral embedding or replace
GenePT with PPI coordinates.

The selected farthest192 full240 FiLM teacher and all-cell final donor keys were
reused without training. The1703 FIT / 82 TUNE / 272 HOLD split, historical treated
cells, current 5-MAD controls, all-cell normalization/reliability, response frame,
donors, full176 identity, C304 metric, 20% withholding, Family64 noise 0.6 and
student 16 epochs are unchanged. Readout stays at temperature multiplier 0.975,
gain 2 and shift ridge 100. Production pointers were not changed.

The topology change is substantial: HOLD roots retain on average 1.540 of their
four old neighbors; only 4.78% retain all four. Observed graph-node fractions
remain similar (HOLD 68.785% → 69.170%). Every root has positive graph weight.

## Diagnostics

All logged gradient norms are finite. Peak total gradient norms range 0.499–0.510.
At epoch 16, retrieval gradient/parameter norm ratios are 0.000890–0.001116 for
GenePT, 0.000282–0.000322 for graph input, and0.0000474–0.0000550 for message
passing. These pathways are learning. The shared metric condition number is
2.30–2.35; distillation retains zero gradient into the metric and temperature,
as intended. Hidden-donor retrieval weight is exactly zero.

Matched HOLD error differences by response-magnitude quartile are:

| Truth-response quartile | Perturbations | Mean PD difference |
| --- | ---: | ---: |
| Q1, weakest | 68 | −0.000658 |
| Q2 | 68 | −0.000158 |
| Q3 | 68 | +0.000106 |
| Q4, strongest | 68 | +0.000533 |

Q1 declines and Q4 improves in all three seeds. Among biological groups with
at least 10 HOLD perturbations, WD-repeat proteins improve in all three
(mean +0.001123, n=15); mitochondrial ribosomal proteins are essentially unchanged
(+0.00000047, n=14). Most other family signs vary by seed. These are descriptive,
overlapping groups, without a multiple-comparison significance claim.

The machine-readable summary recomputes every group difference against the
matched farthest192 spectral checkpoint. The generic archived error-profile
field `delta_baseline` uses an older reference and must not be interpreted as
the topology effect.

## Replay and artifacts

All three ancestral predictions replayed exactly before training. All three
new student predictions and the all-cell teacher keys replayed exactly in fresh
processes. Checks also passed for graph-off initialization equality, global
GenePT/node alignment, query self-exclusion and invariance to poisoning withheld
donor responses. Both runs completed successfully on mantra-rico-l4; every
published cloud artifact passed its SHA256 check.

- Training revision: `0707c627c1eb4c548bcb16652097ff7063851759`.
- Screen: [Actions 36632180265](https://github.com/pvd232/rico-rebuild/actions/runs/36632180265).
- Confirmation: [Actions 36632288390](https://github.com/pvd232/rico-rebuild/actions/runs/36632288390).
- Unchanged teacher keys SHA256: `17c40d1c3674e5c8e9aadf84767fb06f323ceee22152f81fd7a62607cf8e6ee7`.
- New graph SHA256: `029f8c7fbd37cf810327f9b5c976797eef5dc3893f1f8641270ca6a3e200d484`.
- Viper screen snapshot: `8d559323d21c3b07ceed84452359db5ff3d4642d4a98279bf999ba6d7034ad67`.
- Viper confirmation snapshot: `1fb8500ef88cbbde33b2666fd49cd8f43a5c9e4e70fb6839e3480e535ceeb54a`.

Viper location: bucket `mantra-mlfg-prod-uscentral1-8e7a`, prefix `viper`,
owner `pvd232`, workspace `rico_rebuild`. Checkpoint hashes, input hashes, full
matched group results, relative gradients and replay receipts are in
[interaction_graph_summary.json](../../../../archive/reports/direct_mil_gap/cell_augmentation/interaction_graph_summary.json).

Recommendation: adopt the shared Interaction112 topology for its simpler
representation contract, with the observed tiny HOLD tradeoff explicitly
recorded. The experiment loader still reads the ancestral bundle as a carrier
of frozen node IDs, GenePT and response values; separating those common assets
is packaging cleanup. Neither the old spectral embedding nor its neighbor
weights are required for the replacement's inference computation.
