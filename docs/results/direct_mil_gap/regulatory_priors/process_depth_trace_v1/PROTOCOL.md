# Propagation depth, attenuation and pooling diagnostic

Question: do twelve updates erase useful distinctions, do the first messages transmit weakly, or does pooling remove information that propagation made available?

Observe the unchanged state iteration at depths 0, 1, 2, 4, 8 and 12 using one rollout per query batch. Trace the common zero-update initialization, the latest one-pass propagated-real checkpoint, and the earlier trained program-real checkpoint. Preserve the original seed reinjection, incoming-mass normalization, signs, required-component minimum and feasibility masks. No loss term, graph or gain is changed.

Measure change from initial state, signal on initially unseeded states, update convergence, activation saturation, normalized message cancellation, and the ratio between active-source and full incoming-mass denominators. Derive an infinity-norm contraction bound from the actual fixed coefficients. Measure group-mean projection energy, signed cancellation during pooling, feature similarity and centered kernel participation rank before and after pooling and per-query normalization.

For response-information tests, use only the zero-update activity parameters, which have never been fitted to response targets. Use a fixed 80/20 identity split inside FIT (seed829711). At each depth, fit the same centered linear kernel-ridge estimator, lambda .01, with a fitted response mean and training-kernel mean diagonal scaled to one. Predict all 5,000 genes without an output compression. Compare unpooled named process states, pooled group means, and row-normalized pooled group means. Input dimensionality changes across those three representations; the same estimator and scale convention are used. No hyperparameter search occurs.

The existing groups were built using graph/identity annotations from FIT, without response outcomes. Trained activity parameters are used for descriptive geometry only, avoiding response leakage into the internal FIT validation. Refit the fixed ridge procedure on all FIT to report TUNE and HOLD for every representation and depth. These isolated readout scores do not represent the full heterogeneous model.

Separately, evaluate each saved full predictor at all six depths with its own fitted program maps, scales and decoder frozen. Preserve AG context and the old terminal-route mode recorded by that checkpoint. Cache backbone coefficients and collect pooled activity states in one rollout. Verify depth-twelve replay against the archived scores. These are reliance interventions, not independently trained depth comparisons.

Run observer value/gradient parity tests first. Each diagnostic Python invocation has a ninety-second cap on the existing L4 runner, with data resident on CUDA during numerical work. Report failed attempts, all scores, input/checkpoint hashes and resource usage. No new full training or sparsity architecture is launched under this diagnostic.
