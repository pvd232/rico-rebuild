# Matched P7 gate benchmark

One paired seed, 123465, with the verified adaptive TUNE-selection recipe.
The fitted model, six independent process fields, query pathways, priors,
matching data, teacher, optimizer, random initialization and draws are otherwise
unchanged.

- Centered: g = 2 sigmoid(z), with final affine weights and bias zero at
  initialization, so the effective gate is one. The gate can learn.
- Frozen: g = 1 + 0 z. The exact same gate parameters and forward path are
  initialized, but the gate outputs one and sends zero gradient through logits.

Both arms calibrate the actual initial unit-gated field contributions with the
unchanged target and response RMS cap; unlike the prior 0.9 gate, no factor of
0.9 enters calibration. The matched receipt checks the resulting field gains
and draw hashes. The exact same TUNE early-stopping criterion is applied to both
arms (minimum 8, patience 5, maximum 32); HOLD outcomes remain off-worker.
The selected checkpoint is hashed before creating HOLD predictions.

Selected-model diagnostics include per-field gate/logit/support statistics,
per-field zero and mean-fixed interventions, all-one and all-process-zero
interventions, contribution removal and gated input RMS on TUNE, and sampled
gate-specific parameter/gradient norms. Contribution removal includes the
decoder's existing cap, not an additive decomposition. Frozen gating retains
the same parameter group but sends zero gradients; any weight decay on unused
internal gate parameters cannot change its constant output.

The isolated worker supervisors collect only compact receipt-bound evidence and
release their own workers under a hard 45-minute runtime bound. Checkpoints
remain on approved remote storage. Independent local VIPER scores use the exact
historical TUNE/HOLD target hashes.
