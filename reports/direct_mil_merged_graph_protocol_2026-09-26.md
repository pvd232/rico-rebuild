# Single-G predictor replacement protocol — 2026-09-26

User-confirmed scope: replace standalone PPI112 plus old G in the predictor with one merged G. Keep the original spectral-PPI G in the separate cell-embedding comparison.

## Routes

| Arm | Predictor input | G topology | Teacher cell conditioning | Status |
|---|---|---|---|---|
| fc_baseline | Family64 + PPI112 (176D) | none | Family64 + Control64 | replay |
| fc_graph_spectral | Family64 + PPI112 + G64 (240D) | original spectral PPI | Family64 + Control64 | replay |
| fc_graph_ppi112 | Family64 + PPI112 + G64 (240D) | frozen PPI112 | Family64 + Control64 | replay |
| fc_merged_spectral | Family64 + G64 (128D) | original spectral PPI | Family64 + Control64 | new, matched comparator |
| fc_merged_ppi112 | Family64 + G64 (128D) | frozen PPI112 | Family64 + Control64 | new, requested replacement |

The entire trained predictor uses the new 128D route at training and inference. The standalone PPI112 block is absent from its input, rather than concatenated alongside G. The KNN-PPI-GNN/GenePT graph operator is unchanged: frozen PPI112 changes graph neighbors and weights; graph message weights, text projection, and mixing strength are trained jointly with the predictor. Family-based seeds, response projection, observed FIT clamping, GenePT features, and FIT root exclusion are unchanged. This does not rebuild the upstream frozen Family64 or Control64 bundles.

F+C is the selected teacher-conditioning variant: its identity input contains no G. The separate earlier F+C+G cell-conditioning reference continues to use the original frozen spectral-PPI G (identity-combination run 36280189672). It is retained as a reference, not inserted into the F+C teacher for this test. Teacher response64 and four attention heads remain fixed.

## Controls and verification

- Seed 123460; two new graph/student fits, 16 epochs each, identical initial tensors and batch order.
- New 128D initialization retains the original Family64 weights and zero G weights; compare against the original student with its PPI112 input zeroed.
- Same frozen F+C teacher checkpoint/keys, aligned loss, optimizer, retrieval scores, FIT coefficient memory, decoder, and control shift.
- Removing the 112D block also reduces first-layer parameters; compare topology within the two matched 128D models to isolate graph topology.
- Replay all three cached references from run 36281523593 on the current L4. Require saved/reloaded predictions to match within 1e-6 and canonical F+C HOLD within 2e-6.
- Verify changing the discarded direct PPI112 input has exactly zero effect with graph tensors fixed.
- Save graph tensors, topology/projection files, learned G64 states, checkpoints, predictions, input manifests, source, and checkpoint hashes.
- Rank TUNE before scoring HOLD in this run. Earlier HOLD results have already been seen; this is an exploratory single-seed ablation, not a fresh confirmatory holdout.
- Report TUNE and HOLD for all five arms, with paired perturbation bootstrap intervals for changes on HOLD. These intervals do not measure training-seed uncertainty.
- Run only on mantra-rico-l4 via the existing self-hosted Actions runner. Persist and verify all outputs in ViperCloud.
