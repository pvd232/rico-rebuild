# Shared process programs: capped continuation

This tests the missing learned process-to-expression map. The existing model can
reweight annotated terminal routes, but cannot express a new target effect when
a process has no terminal edge. The new field is `normalize(activity) @ U @ V.T`.
Both maps train jointly with the existing backbone, AG encoders, activity graph,
13 terminal channels and common nonlinear expression decoder. There is no
baseline-error target and no frozen prediction arm.

The old AG region/occupancy/cis context route remains active. The mechanism also
retains the compiled AG terminal edges. This experiment does not add dynamic
conditioning of activity transitions by learned AG embeddings.

The program uses membership-seeded activity dynamics, omitting the direct gene
knockout seed in this additional branch. Its process states are pooled by the
existing FIT support groups; unsupported process states share a fallback group.
The direct gene knockout and all old terminal routes remain in the original
activity branch. Explicit seeds are an optional argument to the existing
vectorized dynamics; the old default is unchanged.

## Initialization and capacity

One fixed 80/20 identity split inside FIT checks ranks 16, 64 and 128 against an
uncompressed ridge readout of the same grouped process states. That check uses
untrained activity parameters and fits the response basis only on the internal
training identities. The smallest rank within .001 Pearson and 10% prediction
RMS error is selected; if none qualifies, rank 128 is used and the shortfall is
reported. It does not select using TUNE or HOLD.

U and V are then initialized from direct full-FIT response targets with the
same ridge algorithm in the real and rewired arms. This is explicitly supervised
FIT training, not an external biological prior, and uses no baseline residuals.
No intercept is added: zero process activity gives zero additional field.
The initialization's FIT scores are in-sample and are not generalization evidence.

The program field has per-query RMS at most one. Its decoder strength starts at
5% of a fixed FIT response reference, calibrated with FIT inputs only. Its own
conservative per-query effect bound is 25%; the old channels retain their separate
25% bound. Both projection norms are bounded. These are shared-decoder inputs,
not an independently trained correction added to a frozen model's prediction.

## Controls and endpoint

All four arms receive six identical 128-query minibatches, identical hiding and
RNG streams, the same deployed-readout objective, alignment weight one, and full
FIT reconstruction each step. Existing Adam history is retained; new columns get
zero-padded moments, and U,V receive a new optimizer group. The expanded gain
vector retains the inherited Adam step counter as well as the old moments.

- Terminal control: continue the verified real model without programs.
- Real programs: continue that model with correct membership seeds.
- Rewired programs: same parent; rewire only the added program's seed assignments
  with role- and split-specific double-edge swaps. Preserve perturbation and
  process degrees, zero coverage and per-query seed weights. Weighted process
  totals may change. The old mechanism and AG remain correct.
- Heterogeneous baseline: continue the verified native heterogeneous checkpoint
  for the same number of updates, using its native architecture and readout.

TUNE and HOLD are reported before and after the fixed updates, with the trained
program disabled as an evaluation intervention. Paired identity bootstrap
intervals are conditional on these fitted checkpoints; they do not measure
variation across training seeds. HOLD is development evidence.

This is a diagnostic checkpoint continuation. It does not satisfy the separate
requirement to rebuild and train the full model and upstream inputs from scratch.
The entire four-arm Python probe is capped at 180 seconds. Tests first validate
old-route parity, new prediction reach, gradients, scale bounds and optimizer
state preservation. Data and training operations remain on CUDA; host transfers
serve setup, diagnostics and checkpoints.
