# Bounded continuation and fixed-teacher replication of the frozen C baseline

Baseline: user-approved balanced304 pre-normalization, canonical student123460,
teacher123460/25, student16, TUNE0.3666266062642814/HOLD0.5901421284129432.
Do not overwrite its receipt, artifacts or go-forward pointer.

1. Load its model and Adam state. Reconstruct shuffle and donor-hide generators
   through16 and compare all192 batches/masks against the original archived
   episodes. Verify exact baseline predictions and gradient diagnostics. Verify
   a train step consumes no global random numbers; there is no dropout. This
   permits an exact continuation despite the original checkpoint omitting RNG.
2. Continue17-32 at studentLR0.0001 (existing full-transfer32 schedule), W0.3x,
   temperature0.1x, log-ratio30x. No optimizer reset or other change. Compare only
   canonical16 and32 on TUNE; ties favor16. Freeze duration before new HOLD scores.
3. Train student123461 and123462 from fresh initialization for that duration,
   teacher fixed. No best-seed selection, ensemble or adaptive extension. Report
   all scores and mean/sample standard deviation across the three student seeds.
4. Retain per-epoch fixed-FIT diagnostics, parameter-relative gradients and
   updates, norms, learned scaling, conditioning, loss conflicts and clipping.
   Reuse the pinned FIT response-magnitude bins and biological family definitions;
   report all perturbation errors and regressions relative to the frozen C16.
5. Replay every checkpoint in a fresh process, verify input immutability and
   publish artifacts to Viper. Subsequent readout calibration uses the canonical
   checkpoint at the TUNE-selected duration, with a declared bounded grid and
   FIT-only ridge fitting. Preserve the original baseline independently.

This checks student variation conditional on one teacher; it does not establish
independent full-pipeline replication. HOLD remains a development endpoint.
