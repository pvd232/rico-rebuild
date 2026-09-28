# Implementation review before launch

Reviewed the actual GraphStudent forward, query-specific KNN construction,
student loss, full fading teacher training, checkpoint factory, replay and
artifact publication paths. No repository AGENTS.md was present.

- Fresh initialization: generic factory follows the prior constructor and seed
  scoping; preflight requires exact state equality for all four established seed
  pairs. The original auxiliary Linear is inert and retained for initialization
  parity. No old model weights, keys or predictions enter training.
- Anchor: calls the existing teacher trainer with anchor_dims=128. Its fading
  schedule and epoch-15 stop remain unchanged; teacher states and keys are
  checked after each student save.
- VarPro normalization: solve covariance divided by sample count, ridge 1e-4;
  regularizer uses output-count division, matching mean squared error. Bias is
  unpenalized. Fixed ridge avoids an omitted feature-dependent penalty gradient.
- Envelope derivative: numerical preflight compares detached optimum with the
  full differentiable solve in float64. Positive ridge makes the solution unique.
  Full-FIT reconstruction gradients are computed at every update, not through a
  stale once-per-epoch decoder.
- Decoder diagnostics: fivefold splits affect the readout only. Reports explicitly
  state that the student/upstream pipeline is not cross-fitted. Saved readouts
  are replayed, and no inference function consults them.
- Episode masks: a common hidden donor set includes all minibatch queries. The
  same mask removes retrieval values, direct observed graph clamps and indirect
  KNN response proxies throughout both message-passing hops. KNN neighbors are
  selected again from allowed donors; zeroing only direct nodes is insufficient.
- Poison check: changing hidden response64 seeds, donor coefficients and teacher
  keys must leave graph seeds and predictions unchanged. No-mask graph rebuild
  must reproduce the pinned graph within 5e-5 and observed flags exactly.
- Fixed upstream limitation: response-informed FIT descriptors and projection
  stay fixed. This is stated plainly rather than described as a full held-out
  pipeline simulation.
- Controlled training: minibatch shuffle, initialization, optimizer and stopping
  are matched. Episode sampling uses its own generator. No dropout or batch-norm
  appears in the student; the full-FIT readout pass changes no running statistics.
- Verification: baseline scores must reproduce within 1e-7 and float32 reference
  FIT losses within 1e-6. Every saved model, predicted array, full-FIT loss and
  analytic decoder must replay within 1e-6 in a fresh process. Cloud files are
  individually hash-verified before reporting success.

These are scoped code-review findings, not a claim that experiments will improve
HOLD. The runtime preflights are required before training proceeds.
