# Architecture cleanup and conditional ablations

Status: implementation passed 26 CPU tests on PyTorch 2.14.1+cpu with VIPER pinned at f1559e581514c414aa0d73e6efc992996e04f47f. Fourteen stage configs validate and the publisher imports successfully. GPU training has not run. Desktop Commander reports the compute-access machine offline. The accepted score remains the pinned pre-cleanup result; new architecture performance is unknown.

## Model changes

The production constructor uses RetrievalQuery.query_projection, a fixed-basis decoder, and direct typed process activities. It constructs zero terminal activity channels. It imports no learned-basis or historical multi-program implementation. D is a buffer; U and A are learned; V = D A. Historical programs and diagnostic graph modes remain available to historical callers. The active graph selects its explicit context interface.

The terminal_reference experimental constructor supplies the control for the thirteen-channel initialization ablation. It computes the historical initialization and removes its zero prediction columns. The response_only constructor initializes exclusively from FIT response-factor products. It receives no old predictions, old weights or distillation targets. Both arms use the same fresh student/teacher seeds, inputs, objectives, readout width and schedule. This isolates the terminal initialization package after the algebraic cleanup. A pinned old-code eight-pass replay remains a separate integration check.

## Training and stopping

Canonical seed 123460. Each training stage builds a fresh teacher for 25 epochs, then alternates one predictor FIT pass and one teacher epoch. Maximum 32 predictor passes; constant LR for eight passes, cosine decay to 0.1 times the initial LR through pass 32. Checkpoint selection uses TUNE Pearson Delta. HOLD is evaluated only after selection and supplies descriptive development evidence.

Minimum 16 passes. A branch may stop if it is at least 0.003 below its matched reference at each of the last four same-budget passes AND its best value over those four improves by at most 0.0002 over the earlier best. The reference curve must be supplied explicitly in the declared config. A plateau may stop training after eight passes without a best-score improvement greater than 0.0001. Budget exhaustion is recorded separately from convergence. If leaders are still improving at 32 passes, extend both the leader and its matched control together before making a convergence claim.

Measure paired per-identity differences and intervals from saved predictions. A positive branch requires >=0.0005 TUNE improvement and a positive paired 95% lower bound, or positive direction in a second matched seed. Borderline branches finish their budget and remain inconclusive. This is a selection rule; final component results must retain every arm and seed.

## Ordered suite

1. Initialization: terminal_reference versus response_only. A negative result triggers diagnosis of scaling/conditioning before architecture expansion. No legacy initialization is silently restored.
2. Program identity: scalar aggregate, aggregate plus seven contrasts, aggregate plus all 32 per-program gene products. Extra gains start at zero; the initial prediction is shared. Every feature is query-RMS bounded and shares the same L1 gain budget. The full variant has 33 fields and 161 total per-gene inputs (128 response + 33 program).
3. AG graph interface: if richer program fields win, use that decoder; otherwise use the scalar decoder. Compare bounded multiplier, full affine FiLM, and context off. Affine FiLM has a learned coordinate scale and additive shift, identity initialization, and reference state RMS scaling. The off arm disables the regulatory-to-gene context interface; it is not a complete removal of every AG data source. Any active loading conditioner is disabled in this comparison. Compare region-feature shuffle/zero controls separately before claiming AG biological specificity.
4. Program loading conditioner: off, zero-feature MLP, true AG/TF features, and coverage/degree-stratified shuffled features, on the selected decoder. The true/shuffled arms pool AG regions to output genes and concatenate signed TF evidence summaries. Conditioning occurs at V, after process coefficients are inferred and before expression decoding. It differs from graph-state FiLM. Its residual can introduce gene directions outside span(D); report that change explicitly. New trials normalize each pooled AG vector; do not equate their scores with the historical conditioner trial.
5. Process fallback: common fallback versus evidence-shared process readout. The shared map consumes seven role counts and incoming/outgoing mass per mechanism relation. It learns on all processes and contributes alongside group coefficients. Unsupported nodes with different evidence descriptors can receive different learned loadings. Identical descriptors remain indistinguishable. Process-source/pathway hierarchy descriptors are a possible follow-up if this trial is limited by descriptor collisions; report collisions and FIT/HOLD coverage.
6. Propagation: depth 0 versus 12 using the same selected program interface and fallback. Both use typed membership seeds. Terminal outputs remain absent.
7. Reconfirm combined selected changes against the clean scalar model. Interactions can invalidate sequential gains. Architecture remains provisional until this matched comparison completes.

## Final contribution study

Freeze the architecture first. Fresh full-budget training: complete model, heterogeneous graph off, process programs off, both off. This 2x2 comparison estimates each contribution and their interaction. Any shared AG loading conditioner must have the same declared setting across the factorial; disabling the graph encoder alone retains the region evidence encoder if loadings consume it.

Family64 requires a separate dependency-aware rebuild. Main Family64 supplies student inputs, retrieval identities, teacher identity inputs and graph proxy similarity. A control-specific Family64 also contributes to control-state prediction and gene shift. A student-only zero mask is a local input test. A complete removal must rebuild all these paths and retrain teacher and control components. This removal is not implemented by the current config and must not be labeled completed.

The replacement candidate sends raw GO and CORUM memberships to typed gene–annotation/complex nodes; gene-family membership belongs naturally in the same heterograph. Catalyst, inhibitor and reaction participation remain process evidence. Shared identifiers may link the two encoders. Relation-specific projections/pooling learn jointly from FIT. Query exclusion still applies to observed response seeds. Control prediction needs its own trainable input path. Removing the supervised Family64 projection alone does not make all upstream preprocessing end-to-end; the fixed FIT response basis, Interaction112 and prepared graph assets remain explicit dependencies.

## Execution gates

CPU tests cover decoder response initialization, basis immutability, process gradients, process dynamics parity, vector/scalar initial-function equality, affine-context behavior and stopping rules. Full CUDA constructor/reload and VIPER objective/metric verification must pass before training results are accepted. Each saved model uses schema 3 and serializes its architecture. Old schema-2 checkpoints remain reproducible with their pinned code.

Keep shared inputs resident where the VIPER execution process permits it. Execute one arm at a time on the L4. Save predictions, selected checkpoint, training trajectory, termination reason and source/input hashes. Shut down the GPU after artifacts are saved or on failure. Do not queue a GPU workflow against an unavailable runner.

## Validation record

Command: `PYTHONPATH=src python -m pytest -q tests/test_shared_program_cleanup.py tests/test_shared_program_objective.py tests/test_shared_program_contract.py`.

Result: 26 passed, 2 upstream sparse-tensor warnings, 3.61 seconds. The synthetic full-constructor test covers fixed-basis construction, exact trainable-parameter optimizer coverage, strict checkpoint replay, scalar/full-vector initial prediction agreement, reference initialization, AG off/affine interfaces, real/zero loading conditioners, evidence-shared fallback, and component disabling. A degenerate shuffled control with no informative moved genes is rejected.

This is CPU software validation. No full-data CUDA score, VIPER benchmark confirmation, 32-pass run or Family64 rebuild has occurred. The frozen accepted five-seed score is unchanged historical evidence. New-model performance remains unmeasured.
