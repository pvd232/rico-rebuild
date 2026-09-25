# Stage 1 implementation review

Base: edd080b3fbf3e82d04cc799628e3f048c7bf70aa.
Candidate: task-only response_objective package, its test file, and the added
coefficient_stage1 branch of the existing registered workflow.
Reviewer: implementing assistant; this is not an independent second-person review.

## Contract checked

Observed-effect and matched-control sources are different named arms. Teacher
and values stay fixed. Every encoder is initialized from the same per-seed RNG.
No old encoder is reused with a new key basis. FIT references exclude self;
TUNE donor references use FIT donors only. Calibrated temperature is computed
AFTER self masking. LossWeights defines every optimized scalar and explicitly
assigns zero weights to monitoring terms. autograd.grad observations must leave
parameter buffers/RNG/optimizer updates unchanged. Parameter gradients are checked
against the actual backward pass before clipping. HOLD response labels are not
loaded until all checkpoint decisions and prediction files exist.

## Counterexamples and repairs before execution

P1, blocking, self similarity: including a FIT diagonal in the adaptive maximum
could change weights even after excluding self from softmax. loss_terms masks
before both operations; the large-diagonal counterexample is in the test suite.

P1, blocking, diagnostic contamination: TUNE backward could write optimizer .grad.
derivative_ledger uses autograd.grad; run_one rejects any populated buffer before
FIT backward. Eight paired observer-on/off updates and RNG checks are tested.

P1, blocking, source semantics: a tensor named response could still derive from
controls. Each arm saves its precise NPZ field, array hash, transformation and key
hash. The observed arm explicitly reads coefficient_targets_fit. The historical
arm additionally reconstructs the frozen donor block exactly before fitting.

P2, repaired, repeated tensor aliases: TUNE masked_similarity initially aliased
similarity, which conflicted with canonical derivative-boundary naming. A clone
preserves forward values while providing an explicit distinct graph operation.

P2, repaired, misleading updates: diagonal-zero weights produce zero gradients,
not necessarily detached parameters. Records distinguish zero from disconnected;
any disconnected trainable parameter during actual optimization now fails.

P2, repaired, metric timing: observation occurs at epoch 0 and after each completed
update. Loss/PD/TUNE diagnostics refer to the same state; the following optimizer
change is stored separately as next_update.

P2, remaining scope: pure coefficient Pearson is basis-dependent, and supervised
Family64 may differ in FIT/out-of-sample information. These are explicitly
registered later stages, not corrected under the cover of a key-only comparison.

## Validation status at submission

Scoped Ruff checks and formatting pass. Scoped Pyright: zero errors/warnings.
Local pytest collection is blocked by missing h5py in the separate Mac environment;
no dependency installation or local numerical result is claimed. The original
runner environment was checked: h5py, pytest, Ruff and Pyright are present.
The workflow requires all focused tests before training. Verdict: execution gate
pending, not yet accepted. A subsequent journal entry must record the actual
CUDA/test/replay results before this stage is called verified.

The complete in-scope definitions were inspected after formatting. External
preprocessing and the old graph's mathematical correctness are not reapproved
by this review; their immutable hashes define this stage's comparison boundary.
