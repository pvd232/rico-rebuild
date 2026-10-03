# Architecture cleanup and conditional ablations

Status (2026-10-03): the initialization A/B is complete. C0 historical initialization reached TUNE 0.6620431673 / HOLD 0.6219074299; clean C1 reached TUNE 0.6620484035 / HOLD 0.6219047283. Both selected pass 8, stopped at pass 16 for plateau, and independently reproduced exactly through VIPER. The active source now rejects historical initialization and removes its implementation and config. Historical evidence remains pinned to PR #6 commit cc7b2891d601e701454aefdb6acf2bdcfd7a0292 and its ViperCloud receipts. Steps 2–8 are prospective until their individual receipts report completion.

## Model changes

The production constructor uses RetrievalQuery.query_projection, a fixed-basis decoder, and direct typed process activities. It constructs zero terminal activity channels. It imports no learned-basis or historical multi-program implementation. D is a buffer; U and A are learned; V = D A. Historical programs and diagnostic graph modes remain available to historical callers. The active graph selects its explicit context interface.

The response_only constructor initializes exclusively from FIT response-factor products. It receives no old predictions, old weights or distillation targets. The removed historical control is reproducible only with its pinned historical source; it is not an active architecture option.

## Training and stopping

Canonical seed 123460. Each training stage builds a fresh teacher for 25 epochs, then alternates one predictor FIT pass and one teacher epoch. Maximum 32 predictor passes; constant LR for eight passes, cosine decay to 0.1 times the initial LR through pass 32. Checkpoint selection uses TUNE Pearson Delta. HOLD is evaluated only after selection and supplies descriptive development evidence.

Minimum 16 passes. A branch may stop if it is at least 0.003 below its matched reference at each of the last four same-budget passes AND its best value over those four improves by at most 0.0002 over the earlier best. The reference curve must be supplied explicitly in the declared config. A plateau may stop training after eight passes without a best-score improvement greater than 0.0001. Budget exhaustion is recorded separately from convergence. If leaders are still improving at 32 passes, extend both the leader and its matched control together before making a convergence claim.

Measure paired per-identity differences and intervals from saved predictions. A positive branch requires >=0.0005 TUNE improvement and a positive paired 95% lower bound, or positive direction in a second matched seed. Borderline branches finish their budget and remain inconclusive. This is a selection rule; final component results must retain every arm and seed.

## Ordered suite

1. Initialization: completed historical-control versus clean comparison, as recorded above. Historical initialization is removed.
2. Program identity: scalar aggregate, aggregate plus seven contrasts, aggregate plus all 32 per-program gene products. Extra gains start at zero; the initial prediction is shared. Every feature is query-RMS bounded and shares the same L1 gain budget. The full variant has 33 fields and 161 total per-gene inputs (128 response + 33 program).
3. AG graph interface: if richer program fields win, use that decoder; otherwise use the scalar decoder. Compare bounded multiplier, full affine FiLM, and context off. Affine FiLM has a learned coordinate scale and additive shift, identity initialization, and reference state RMS scaling. The off arm disables the regulatory-to-gene context interface; it is not a complete removal of every AG data source. Any active loading conditioner is disabled in this comparison. Compare region-feature shuffle/zero controls separately before claiming AG biological specificity.
4. Program loading conditioner: off, zero-feature MLP, true AG/TF features, and coverage/degree-stratified shuffled features, on the selected decoder. The true/shuffled arms pool AG regions to output genes and concatenate signed TF evidence summaries. Conditioning occurs at V, after process coefficients are inferred and before expression decoding. It differs from graph-state FiLM. Its residual can introduce gene directions outside span(D); report that change explicitly. New trials normalize each pooled AG vector; do not equate their scores with the historical conditioner trial.
5. Process fallback: common fallback versus evidence-shared process readout. The shared map consumes seven role counts and incoming/outgoing mass per mechanism relation. It learns on all processes and contributes alongside group coefficients. Unsupported nodes with different evidence descriptors can receive different learned loadings. Identical descriptors remain indistinguishable. Process-source/pathway hierarchy descriptors are a possible follow-up if this trial is limited by descriptor collisions; report collisions and FIT/HOLD coverage.
6. Propagation: depth 0 versus 12 using the same selected program interface and fallback. Both use typed membership seeds. Terminal outputs remain absent.
7. Reconfirm combined selected changes against the clean scalar model. Interactions can invalidate sequential gains. Architecture remains provisional until this matched comparison completes.

## Final contribution study

Freeze the architecture first. Fresh full-budget training: complete model, heterogeneous graph off, process programs off, both off. This 2x2 comparison estimates each contribution and their interaction. Any shared AG loading conditioner must have the same declared setting across the factorial; disabling the graph encoder alone retains the region evidence encoder if loadings consume it.

Family64 requires a separate dependency-aware rebuild. Main Family64 supplies student inputs, retrieval identities, teacher identity inputs and graph proxy similarity. A control-specific Family64 also contributes to control-state prediction and gene shift. A student-only zero mask is a local input test. A complete removal must rebuild all these paths and retrain teacher and control components. The biological and biological_shuffled configurations now implement this dependency-aware removal with separate trainable student, teacher and control membership encoders; see FAMILY_METHODS.md. Implementation and CPU validation do not establish CUDA/VIPER or performance completion. The study runs only after the selected architecture and contribution factorial are verified.

The replacement candidate sends raw GO and CORUM memberships to typed gene–annotation/complex nodes; gene-family membership belongs naturally in the same heterograph. Catalyst, inhibitor and reaction participation remain process evidence. Shared identifiers may link the two encoders. Relation-specific projections/pooling learn jointly from FIT. Query exclusion still applies to observed response seeds. Control prediction needs its own trainable input path. Removing the supervised Family64 projection alone does not make all upstream preprocessing end-to-end; the fixed FIT response basis, Interaction112 and prepared graph assets remain explicit dependencies.

## Execution gates

CPU tests cover decoder response initialization, basis immutability, process gradients, process dynamics parity, vector/scalar initial-function equality, affine-context behavior and stopping rules. Full CUDA constructor/reload and VIPER objective/metric verification must pass before training results are accepted. Each saved model uses schema 3 and serializes its architecture. Old schema-2 checkpoints remain reproducible with their pinned code.

Keep shared inputs resident where the VIPER execution process permits it. Execute one arm at a time on the L4. Save predictions, selected checkpoint, training trajectory, termination reason and source/input hashes. Shut down the GPU after artifacts are saved or on failure. Do not queue a GPU workflow against an unavailable runner.

## Validation record

The clean source passes 28 CPU checks across `test_shared_program_cleanup.py`, `test_shared_program_objective.py`, and `test_shared_program_contract.py`. Full-data CUDA and independent VIPER parity passed for the completed clean-initialization arm. Every new arm must pass VIPER objective recomputation and artifact checks before it enters selection.

## Automated execution amendment, registered before step 2

`python -m rico.commands.run_architecture_suite --root .` executes sequential fresh subprocesses on the L4. Every new architecture gets up to 32 passes. For these decision runs, plateau patience is set to 32 so borderline results finish the budget; the prescribed four-pass negative rule remains available against an explicitly supplied same-budget reference. The LR schedule stays tied to 32 passes. Budget exhaustion is not convergence. No convergence claim is made without a matched extension for still-improving leaders.

Selection computes float64 per-perturbation Pearson Delta differences from aligned TUNE predictions, with a 10,000-resample paired percentile interval (seed 20261003). A branch advances only at delta >=0.0005 and a positive 95% lower bound, or positive direction in a second fresh matched seed. Unqualified branches retain the preceding architecture. Among qualifying variants choose the highest TUNE. Shuffled loading features are a negative control and cannot become the deployed architecture; real-versus-zero and real-versus-shuffled evidence is retained separately from architecture selection. Sequential comparisons are exploratory and intervals are not adjusted for multiplicity.

Step 7 trains both the selected package and clean baseline freshly at seed 123462 with the full 32-pass budget. If the package does not satisfy the same selection gate, the clean architecture is frozen. The factorial then trains all four cells at seed 123463, with full 32-pass budgets and the same loading-conditioner setting. All predictions, trajectories, declared configs, source hashes and decisions are retained, including failed branches. Final selected/control independent confirmation and Family64 replacement are subsequent required gates; a completed factorial alone does not mark the overall task complete.

After each successful candidate, small selection records are separately sealed in ViperCloud before native cloud-verified local artifact eviction. No run inputs are deleted while active. The controller resumes only when recorded source and config match exactly. Remaining Family64 and prepared-input dependencies are declared above and will be revised when the dependency-aware rebuild is implemented.

The contribution factorial also reports paired graph and process main effects and the interaction `full - no_graph - no_process + neither`, with 10,000 perturbation bootstrap resamples for TUNE and descriptive HOLD. The main graph effect averages its effect with and without process; the main process effect averages its effect with and without graph. These post-selection contrasts do not change the frozen architecture.
