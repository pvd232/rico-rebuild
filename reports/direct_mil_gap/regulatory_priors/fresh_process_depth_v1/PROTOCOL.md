# Fresh direct versus propagated process programs

This fixed short experiment asks whether the twelve recurrent activity updates help early joint learning once process programs and the predictor are initialized afresh. Both representations have a matched membership-rewired control.

The four arms are direct-real, direct-rewired, propagated-real and propagated-rewired. Direct uses depth zero and propagated uses depth twelve. All use the same existing 2,981 pooled groups, rank-128 U/V maps, shared decoder, active AG context, objective and zero-update predictor initialization. The original thirteen-channel terminal route is disabled in every arm.

The groups themselves incorporate two rounds of typed graph refinement from FIT intervention signatures. This isolates the additional recurrent propagation; it does not compare all graph knowledge against completely independent membership annotations. Rewiring preserves role/split-specific query and process degrees and per-query seed weights. Weighted process mass and grouped effective rank are recorded where relevant rather than assumed equal.

Each arm reconstructs its U/V initialization from direct FIT responses using the same ridge coefficient and a freshly computed FIT-only rank-128 response basis. No trained predictor state, old program weights or baseline-error targets enter initialization. A zero-update random model created during this run is shared to ensure exact paired initialization. Previously built FIT-derived teacher keys, descriptors, response basis, donor values and control predictions are declared upstream inputs; upstream models and assets are not rebuilt here.

Each arm receives one complete shuffled FIT pass in batches of 128, with identical batches, hiding masks and CUDA RNG streams. The complete objective is retained, including teacher alignment one and full-FIT reconstruction every update. Prediction loss uses the same shared readout as evaluation. Backbone, AG context, process dynamics, U/V and decoder parameters train jointly; optimizer moments start empty. Learning rate is .001 with existing group multipliers; the signed gains receive one .05 Adam update from the example-weighted mean gradient over the full pass.

The program field starts at 5% of the fixed FIT input-derived prediction RMS. Existing 25% per-query prediction and spectral bounds remain. Rank, scale and the one-pass endpoint are fixed before seeing scores. Every arm reports TUNE/HOLD and checkpoint program disabling. Propagated arms additionally report depth-zero evaluation at their saved weights.

Runtime is split into two Actions steps, each hard-capped at ninety seconds. No automatic hyperparameter sweep or longer training follows. An interrupted pair is not a completed comparison. Shared initialization, input manifests, response basis, rewired seed assignments and training streams must match before consolidation.

Execution note: the first run's propagated pair reached its cap after saving the real arm. A subsequent capped invocation replayed that checkpoint and trained the missing control from the same zero-update initialization. Training equations, streams and update budgets were unchanged. The reusable workflow now uses three capped invocations: the direct pair, propagated real, and propagated rewired. The original pre-run protocol remains pinned at commit 83f627f16526814fee3b0df63422cb4170fc5f23.

This is an early-learning screen, not a converged accuracy result. HOLD remains development evidence; identity-bootstrap intervals are conditional on this one run and do not represent training-seed uncertainty. The next decision concerns whether deeper propagation warrants a longer matched test.
