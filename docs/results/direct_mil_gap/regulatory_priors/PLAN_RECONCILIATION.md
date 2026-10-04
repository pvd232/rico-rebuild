# Mechanism plan: implementation status

The [fresh 16-epoch matched comparison](fresh_unified_v1/RESULTS.md) is complete. All response-predictor parameters were newly initialized and trained jointly on the complete FIT set. Final TUNE/HOLD: heterogeneous baseline 0.661991354/0.619210641; real priors 0.662274936/0.619135903; shuffled targets 0.662271034/0.619127199. Historical HOLD is recovered, but a substantive biological-input gain is not established. The endpoint audit confirms 80 HOLD queries with zero activity output and another 25 with very weak signals. FIT-learned programs for missing terminal routes remain unimplemented. The upstream teacher and cached control-state predictions were reused, so the complete input-to-model rebuild is still outstanding.

[Fresh-training acceptance and remaining rebuild requirements](UNIFIED_TRAINING_ACCEPTANCE.md).

## Historical development record before the fresh comparison

The [older AG integration correction and joint follow-ups](ag_context_v1/RESULTS.md) recover the historical HOLD target. Forced regulatory mixing caused most of the current warm-start penalty; bounded context modulation removes that automatic dilution while retaining AG evidence and learned directed activity. Three joint updates reach TUNE 0.662533157 / HOLD 0.618856263. A further joint update with full-FIT shared-gain gradients reaches 0.662550694 / 0.618861495. Real targets still beat shuffled targets, but activity-disabled HOLD is 0.618870064: net mechanism benefit remains unproven. All results are temporary warm-start diagnostics; fresh unified training remains required.

Earlier follow-ups are retained below as historical results.

The [preserved-mechanism warm start](preserved_mechanism_v1/RESULTS.md) restores the successful backbone while retaining the learned signed activity model and calibration exactly. Its measured mechanism effect is unchanged. Reinitializing only the older AG response-message parameters gives TUNE 0.662405587 / HOLD 0.618767230, with all topology and assay inputs retained. Real mechanism targets still exceed checkpoint shuffling. The saved, replay-verified warm start remains below historical HOLD 0.618852720; the remaining correction concerns the older AG route. No training update or full run was launched.

The [baseline recovery investigation](baseline_recovery_v1/RESULTS.md) is complete: the historical checkpoint replays at TUNE 0.662507765 / HOLD 0.618852720, but the complete AG/activity model has not recovered it. Checkpoint interventions identify harmful old AG messages before continuation. Resetting Adam worsens the result; clean direct expression finishing improves FIT while worsening TUNE/HOLD. Three capped Actions probes took 142.53 seconds of main compute in total. Stop extending this parent unchanged; a new integration must preserve the successful starting prediction and test useful AG/activity contribution jointly. No full run was launched.

The [71-second signed-activity joint check](signed_activity_v1/RESULTS.md) is complete. Unit channel directions and a shared bounded signed-gain budget replace free activity-column magnitudes. Four matched updates increase real activity influence from 0.034% to 0.518% of the FIT reference and learn both signs. Correct evidence beats shuffled evidence on TUNE/HOLD, but still loses 0.000008 HOLD to activity-disabled control. That control itself loses 0.000209 HOLD during continuation. Calibration is functional; a robust predictive gain and longer-training stability remain unestablished.

The [58-second activity sign/strength probe](activity_pressure_v1/RESULTS.md) is complete. The actual FIT expression loss pushes the harmful channels to shrink with clean inputs and with training noise. Distal AG is too strong at this checkpoint; reversing it does not help. Weak reversed RNA-process input yields only +0.000006 TUNE / +0.000008 HOLD. The next training correction concerns FIT-supported signed calibration inside the shared decoder, while raw normalization remains causally untested. No model was trained or selected in this probe.

The [saved-checkpoint audit of all 13 terminal activity channels](channel_audit_v1/RESULTS.md) completed in 41 seconds on GitHub Actions. Distal AG accounts for the largest individual removal benefit, recovering 56% of the current HOLD mechanism penalty. Most routes also fail alone, including distal AG and the RNA routes; no standalone channel helps both TUNE and HOLD. Correct distal target assignment has a small held-out advantage over shuffling, which is insufficient to offset its harm. FIT-only diagnosis of signed response translation and fixed channel normalization is the next focused question. No channel subset or new model was selected from these exploratory HOLD comparisons.

The [two-epoch constrained continuation](calibrated_decoder_probe_v1/RESULTS.md) is complete. The decoder correction remains stable for 28 updates, with negligible nonlinear readout damage. Correct mechanism evidence still hurts prediction and its influence falls to 5.22%; the useful-information question remains unresolved. The next diagnostic target is the information carried by individual activity channels, using the saved checkpoints.

The latest [pressure diagnosis and short correction](decoder_pressure_v1/RESULTS.md) completed within separate 90-second compute caps. Preserving the inherited linear response weights prevents the immediate decoder-only degradation. The real mechanism still trails the disabled control after three matched updates, so this is a functioning correction candidate rather than a successful biological model. The full training comparison has not been repeated under the constraint.

The latest [shared-decoder full comparison](shared_decoder_full_v1/RESULTS.md) is complete and negative. AG and downstream activity routes remain active. Real targets lose to shuffled targets; saved-checkpoint tests identify learned response-factor attenuation as the dominant decoder harm. Restoring gains is a diagnostic and does not establish a successful trained model. The immediate unresolved issue is the training pressure on response calibration, followed by demonstrating benefit from correctly assigned evidence.

The [gain-corrected full follow-up](MECHANISTIC_GAIN_CORRECTION.md) has also
completed. The dominant original AG map gains are now bounded during training,
but correct mechanism evidence still ties the matched shuffled control. Stable
execution and structural coverage have not yielded the intended prediction gain.

The downstream routes described below have now been implemented and passed the
GPU integration gate. All three fixed 16-epoch training arms and the final
checkpoint diagnostics have completed. Execution is stable, but the real graph
does not outperform the matched controls or the previous heterogeneous baseline. See
[the implementation and receipts](MECHANISTIC_HETEROGRAPH.md) for the explicit
OmniPath, GO-CAM, stress, Reactome RNA and K562 eCLIP routes, their limitations,
and the retained AG region graph. This does not imply complete biological
coverage or an established accuracy gain.

The audit below is preserved as the historical state **before** that integration.
Its statements about absent inputs apply to the earlier probes, not the current
mechanistic runtime.

---

# The agreed mechanism plan and the implementation gap

The goal is intervention → machinery/process activity → downstream activity or
RNA processing → expression. It includes the existing AG regulatory graph;
restoring that graph alone does not fulfill the plan. The implementation drifted
into process features for donor retrieval before completing the downstream
mechanisms. The user identified this omission. No model result below closes it.

## What actually runs

[The process compiler](../../../../tools/compile_directed_process_graph.py) reads the
pinned Reactome/CORUM/MitoCarta archive. It creates intervention seeds and joins
reaction products to reaction inputs, catalysts, activators and inhibitors.
[The activity module](../../../src/rico/domain/directed_process_activity.py)
executes two directed state updates with shared typed couplings. It then pools
states and projects them into a 256-dimensional prediction hidden state. This
readout is learned from FIT, but is not constrained by RNA target edges or an
explicit terminal activity-to-gene map.

The first two process probes instantiated the heterogeneous gene predictor and
omitted the AG region graph entirely. The corrected
[AG/process core](../../../src/rico/domain/regulatory_process_activity.py)
retains the full reviewed AG graph and joins both inputs before the shared
student nonlinear layers. Its predictions still use donor retrieval. Joint
optimization, bounded scale and a coverage-matched partial rewiring control are
implemented; those properties do not supply the missing biological links.

The previously acquired OmniPath signaling/complex graph is constructed in
[expand_activity_connectivity.py](../../../../tools/expand_activity_connectivity.py).
It is not an input to the new directed process compiler or corrected AG/process
probe. Recovering its identities was useful preparatory work, but its routes
must be explicitly retained in the unified activity model before claiming that
coverage is active there.

## What remains absent

The [source registry](../../../../archive/reports/direct_mil_gap/regulatory_priors/source_registry.json) still records GO-CAM, K562 eCLIP and
the targeted mitochondrial/ribosomal stress mechanisms as not newly ingested.
Generic Reactome records may overlap particular stress mechanisms; that is not
equivalent to an audited, traversed machinery-to-stress route. Existing GO-CAM
descriptor coverage also does not establish that causal activity predicates are
consumed by this runtime.

Reactome's identified RNA-product candidates are retained in the process archive,
but the current readout does not use those identities to constrain expression
targets. K562 expression/compartment feasibility filtering remains incomplete.
The existing disease/TP53 exclusions are only an initial filter. Complex Portal
recovery and typed Metabo import remain pending. No external knockdown response
profiles or PROGENy footprints were imported in these checks.

These gaps explain the mismatch with the agreed experiment: there is a machinery
assignment and a learned prediction input, but the intended downstream routes
are still missing. A positive score from this intermediate model would not
validate those absent mechanisms.

## Resume the original plan

1. Retain the acquired AG TF–region–gene graph and curated TF targets as the
   transcriptional output route. Retain supported OmniPath signaling and explicit
   complex identities in the activity graph. Do not propagate one regulator's
   complete knockout response as though it were a causal activity effect.
2. Complete missing activity links using Reactome reaction semantics and targeted
   GO-CAM predicates. Keep required subunits, alternatives, state modifications,
   compartments and unknown signs distinct. Canonical GeneCatalog identities
   remain authoritative.
3. Add RNA-processing output routes using baseline K562 eCLIP and the explicit
   Reactome RNA candidates. Binding specifies candidate targets; FIT learns
   response direction and strength. These paths may reach expression without
   passing through a TF or regulatory element.
4. Add witnessed machinery-to-stress chains. Keep disruption of mitochondrial
   machinery, impaired translation and ribosome collisions as distinct states.
   Learn whether and how strongly a particular perturbation engages each route;
   do not assign all machinery knockouts to one generic stress program.
5. Learn unknown downstream effects jointly from FIT, with parameter sharing
   where FIT cannot distinguish activities. Preserve the bounded scale and
   coverage-matched controls. Evaluate an explicit activity-to-expression map;
   a hidden input that only changes donor retrieval is an intermediate model.

Metabo remains in acquisition, beginning with typed allosteric, receptor and
transporter relationships. Measure what each source adds to the actual missing
routes; do not count an imported catalogue or a process membership as a completed
intervention-to-expression mechanism.

Before another accuracy comparison, publish a canonical per-perturbation route
ledger distinguishing process assignment, supported downstream path and learned
unknown output. Verify real examples from mitochondrial ribosomes, cytosolic
ribosomes and RNA-processing machinery through to expression, including edge-cut
effects, an active AG route, finite gradients and GPU execution. An explicit
gap is preferable to an invented biological connection.

## Information settings remain unchanged

Baseline binding and curated mechanisms involving held-out genes are allowed.
External knockdown profiles and response-derived footprints are separate data:
Setting A excludes TUNE/HOLD intervention identities before constructing any
derivative; Setting B permits independent external interventions with disclosure
and target-sample overlap checks. Actual target evaluation responses remain
excluded in both. These rules apply to inherited derivatives and checkpoints,
including the still-open DepMap audit. Current Family64 remains Joung-free.

The [AG correction check](AG_PROCESS_INTEGRATION.md) is a narrow implementation
check, not completion of this plan or evidence that the missing mechanisms work.
