# Final RICO ablations and raw input training

Prepared 1 October 2026 before new outcomes, incorporating the additional implementation notes supplied during planning. Status: final study plan; execution has not started. This protocol closes the current architecture search with thirteen planned configurations, a bounded confirmation step, and a complete rebuild of the selected pipeline. Its companion `archive/configs/final_rico_ablation_plan_20261001.json` records the configuration matrix and numerical defaults.

The primary question is whether biological process programs improve the fully trained response predictor. Secondary questions concern process rank, sharing the expression subspace, grouping, early aggregation of program channels, AG-informed gene loadings and recurrent propagation. The final architecture will be one tested configuration. Any untested combination remains outside this study.

## Architecture and common reference

One canonical evidence registry supplies the response-context encoder and intervention-activity encoder. The first constructs a query and retrieves eligible FIT donor responses. The second maps biological intervention memberships into a gene-shaped process field. Their inputs enter one shared nonlinear expression decoder. A common predicted control-state shift produces the established evaluation frame.

The registry preserves canonical identifiers, gene and perturbation axes, source versions, typed relations, direction and sign where supported, coordinates, missingness, confidence, and split eligibility. Each encoder receives its defined view. Refactoring storage must reproduce the existing input tensors and predictions before it is used in this experiment.

The reference uses 2,981 process groups, rank 128, direct memberships with depth zero, and the existing response-SVD/ridge initialization. The original thirteen terminal channels remain disabled. AG context stays enabled and trainable. The fixed 210-dimensional response basis and trainable process expression map remain separate in the reference.

The 128 latent programs currently sum into one 5,000-gene field before the common decoder. The historical decoder has 224 input slots per gene: 210 response-factor products, thirteen original terminal channels and one program field. In the current direct candidate the thirteen terminals are zero, leaving 211 active slots. This aggregation removes program identity at the per-gene decoder input; the field itself can still span 128 expression directions across interventions. All configurations retain the common width-64 projection, paired SiLU and output map unless the table explicitly expands the number of input channels.

## Thirteen planned configurations

| ID | Configuration | Sole intended change relative to the reference | Primary contrast |
| --- | --- | --- | --- |
| A0 | Matched response-context control | Process field disabled; same backbone, AG and common decoder | A1 minus A0: value added by process programs |
| A1 | Correct direct programs, rank 128 | Reference | Core candidate |
| A2 | Rewired direct programs, rank 128 | Role-specific degree-preserving membership rewire | A1 minus A2: value of biological assignments |
| A3 | Correct direct programs, rank 64 | Lower program rank | A3 minus A1: whether stronger compression helps |
| A4 | Correct direct programs, rank 256 | Higher program rank | A4 minus A1: whether useful capacity is missing |
| A5 | Correct direct programs, rank 128, shared expression subspace | Process gene patterns constrained to the fixed 210-dimensional response span | A5 minus A1: benefit or cost of sharing |
| A6 | Correct propagated programs, rank 128 | Existing recurrence at depth 12 | A6 minus A1: additional propagation value |
| A7 | Rewired propagated programs, rank 128 | Same membership rewire as A2, recurrence at depth 12 | A6 minus A7, and (A6−A7)−(A1−A2) |
| A8 | Correct direct programs, eight decoder fields | Original aggregate plus seven independent program contrasts | A8 minus A1: value of preserving program identity at the decoder |
| A9 | Correct direct programs, hierarchical group readout | Existing pooled groups plus constrained process-level deviations | A9 minus A1: value lost through pooling, including the shared fallback |
| A10 | Correct direct programs, gene-loading conditioner control | Trainable gene embedding plus a common conditioner with regulatory feature values zeroed | A10 minus A1: effect of the new parameterization and capacity |
| A11 | Same conditioner with correct AG and TF-target context | Correct output-gene regulatory evidence | A11 minus A10: added evidence; A11 minus A12: correct assignments |
| A12 | Same conditioner with shuffled regulatory context | Output-gene context reassigned within fixed coverage strata | Control for A11 with identical architecture and parameter count |

A0 is the attribution control for adding programs. The established successful heterogeneous architecture has its original eight relations and basis-sum readout; it remains a separately named benchmark reference. The final raw-input run rebuilds that established baseline too, using the common input population, objective coefficients and update budget. Differences from that architecture are interpreted as a model-package comparison.

Every real-versus-rewired comparison has matching rank, decoder, depth and training settings. Rewiring preserves query/process degree by role and split, each query's seed weights and membership coverage. Record effective activity coverage, weighted group geometry and identity-kernel geometry because these can change after signed aggregation. The same rewire is used in A2 and A7 for a given seed.

If A3, A4, A5, A8, A9, A10 or A11 becomes the sole provisional winner, construct its membership-rewired counterpart with exactly the same representation, rank, channel count and basis rule. This is the only possible additional configuration, A13. Thus the study contains thirteen planned configurations and at most one additional matched control. The context permutation in A12 and the membership rewire in A13 answer different questions.

## Expression basis experiment

Let B be the frozen 5,000-by-210 response basis and V the 5,000-by-128 process gene map. A5 enforces V = B A, with A of shape 210-by-128, throughout initialization and training. This permits distinct coefficients from the two encoders while sharing their available gene-pattern span.

Implement the restriction in orthonormal coordinates Q spanning B, with V = Q C. This expresses the same model class while removing the arbitrary column scaling of B from the optimizer. Initialize C from the top 128 response-energy directions within this span, using FIT responses. Initialize the process-to-program map with the same ridge rule as the other arms. Apply spectral bounds to the realized V; with orthonormal Q this is equivalent to bounding C. A one-time projection followed by unconstrained V training does not implement A5.

For A1, A3 and A4, use nested top-64/128/256 FIT response-SVD directions and the same ridge penalty, 0.01 times FIT identity count. All program maps subsequently train jointly. Parameter counts are expected to differ across rank and sharing arms and will be reported; these are deliberate capacity interventions.

Measure the actual predicted process field's energy inside and outside span(B), and its downstream prediction effect. Unweighted basis overlap alone does not establish useful complementarity. The common decoder is already shared in all arms.

## Preserve program identity at the decoder

A8 uses eight program input fields with the same rank-128 U,V maps and width-64 decoder. Keep the existing summed, bounded field as the first input. Partition the 128 initial SVD axes into eight fixed interleaved sets by descending singular value. Compute their eight partial gene fields and seven orthonormal Helmert contrasts between them. Supply the seven bounded contrast fields as additional decoder inputs. These sets are numerical partitions of latent programs; they are not named biological families.

Retain the reference's aggregate-field normalization exactly. Bound each contrast field to per-query RMS at most one with its own FIT-derived fixed floor. The aggregate and seven contrasts share the original total program gain budget and the same 25% prediction bound. Extra channel gains begin at zero, preserving the reference prediction exactly; their input directions are initialized with nonzero gain gradients where the fields carry signal. All gains subsequently train. The thirteen inactive historical terminal slots remain zero.

This expands stored inputs from 224 to 231 and active inputs from 211 to 218. Seven extra channels give the common decoder access to program-specific interactions without materializing a batch-by-gene-by-128 feature tensor. Verify exact initial A1 parity and measure memory and runtime. The comparison isolates channel access under matching initial predictions; it does not increase the linear process map's rank.

## Audit grouping and test hierarchical sharing

Before fitting outcomes, measure within-group activity dispersion at depths zero and twelve, the number of distinguishable FIT activity columns, and the composition of the fallback group. The original support rule requires reachability from at least three FIT identities within two construction steps; the fallback therefore includes weakly supported processes as well as zero-support ones. Record these categories separately.

Existing supported groups begin from identical typed FIT seed signatures and two rounds of neighborhood refinement. The audit must establish where their runtime states actually differ. Avoid interpreting a larger count of process names as additional identifiable information.

A9 keeps the current direct pooled activity vector and appends a bounded process-deviation block. For process p in group g, subtract that query's group-mean state from its state, divided by the square root of the group's size. Retain only deviation columns with response-independent FIT activity variation; processes with no distinguishable FIT activity retain the existing shared fallback. Row-normalize the retained deviation block and multiply by a fixed 0.25. Keep the parent pooled normalization unchanged.

Initialize the parent program coefficients and V from A1 and the new deviation coefficients at zero, giving exact initial prediction parity. The combined process-to-program matrix obeys the existing spectral cap; the fixed child scale constrains deviations relative to the shared parent. Keep the complete training loss unchanged. Report the additional parameter count and geometry. If the audit finds no nonzero identifiable deviation columns at depth zero, A9 reduces to A1 and is recorded as an algebraic redundancy instead of being trained again. The depth-twelve audit remains descriptive; changes are not silently combined with A6.

## Condition gene loadings on regulatory evidence

A10/A11/A12 use the same realization V_g = E_g + f_phi(E_g, AG_g, TF_g, masks_g), with a free 128-dimensional embedding E_g for each of the 5,000 output genes. E begins at the reference V. The conditioner uses one width-64 SiLU hidden layer and a zero-initialized 128-dimensional output layer. It starts at exact A1 prediction parity. The process activation map U remains rank 128. Enforce the same spectral bound on realized V throughout joint training, independent of its parameterization.

Construct AG_g from the existing region evidence encoder, pooling linked regions into a 64-dimensional output-gene context with the frozen cis-link rule. Construct TF_g as a 32-dimensional learned projection of the pinned positive, negative and unsigned regulator-to-output-gene evidence profile. Preserve separate AG and TF availability flags. Source joins must use the 5,000 output-gene axis, not the 2,057 intervention identities. Record coverage, provenance and FIT-only normalization for both axes. No new biological sources or service inference are introduced in this final pass.

A10 receives zero-valued AG/TF context with the same availability flags and conditioner parameter shapes. A11 receives correct context. A12 jointly permutes the regulatory context assignments across output genes within predeclared availability and evidence-degree strata; E and the process memberships remain unchanged. Use fixed permutations, preserve missingness, and report moved assignments. A11 must beat both A10 and A12 to support a contribution from correctly assigned regulatory evidence. A11 versus A1 alone bundles new parameterization and evidence.

The free E path and existing RNA-processing memberships remain available for genes without AG evidence. No latent SVD axis is declared a transcriptional or RNA-processing mechanism. eCLIP evidence retains its source identity in the registry and its actual computational usage is explicitly recorded: original eCLIP terminal channels are disabled in the direct reference. This pass does not claim active eCLIP use from archival presence or invent a transcriptional prerequisite for RNA-processing predictions.

An input-only preflight fixes output-gene coverage, feature shapes, membership masks, permutation and normalization receipts before outcomes. If the required pinned evidence cannot be joined to the output axis or there is no informative matched permutation, mark the regulatory experiment unavailable in this pass and close it with that limitation. Do not turn the final pass into new evidence acquisition.

## Fixed training and evaluation contract

The primary development seed is 123460. Each runnable, distinct configuration receives 16 complete FIT passes, batch 128: 14 updates per pass, 224 updates total for 1,703 identities. Save initial and pass-1/4/8/16 predictions; pass 16 is the decision endpoint. The earlier checkpoints describe learning speed. Every planned configuration reaches that endpoint unless an execution validity check fails, the input-only audit establishes redundancy, or pinned input availability prevents the defined experiment. There is no performance-based early termination at pass four.

Use one saved zero-update common predictor per seed. Backbone, AG and decoder parameters and calibration match exactly where shapes match. FIT-supervised U/V initialization is reconstructed separately for the rank, basis, membership and depth variants. A8/A9/A10/A11/A12 inherit A1's initialized map with zero added contributions, as defined above. The upstream FIT-derived assets remain pinned and common during this ablation pass.

Use the existing complete objective, teacher alignment 1, original loss coefficients, family noise and donor-withholding rules, and full-FIT reconstruction at every update. The gene loss uses the deployed common decoder. All intended predictor modules train jointly. The global response basis and upstream teacher remain fixed during predictor training.

Use the established schedule: AdamW learning rate 0.001 through pass eight and 0.0003 thereafter, retaining original group multipliers; gain Adam 0.05 then 0.015, one example-weighted mean-gradient update per pass; global gradient clip 5. Gain gradients receive the same existing per-pass clipping rule across all arms. Preserve the U/V spectral caps of 1.5 and the process field's 25%-of-FIT-reference per-query bound.

Match nonzero initial program influence across all program arms using FIT inputs only: target 5% of the common FIT reference RMS; if any arm cannot reach that target, use 0.999 times the smallest attainable maximum, capped at 5%, for all program arms. A0 has zero program influence by definition. Keep the common backbone initialization unchanged.

For seed s and pass e, use the established paired schedules: minibatch order seed s+29+e; hiding seed s+7441+e; CUDA training seed 343434+(s−123460)+e. Record and compare complete identity and donor-mask hashes. Null generation uses a documented seed offset for each training seed; a null is never selected by its score.

Primary metric: identity-mean TUNE Pearson delta at pass 16. Secondary outputs: paired identity differences and conditional bootstrap intervals, gene-response MSE, full loss curves, coverage, program influence, gradient/update norms, parameter count, training time, inference time and peak allocated CUDA memory. TUNE is the sole outcome source for architecture decisions. HOLD truth and saved HOLD scores stay outside this new ablation pass.

Existing completed checkpoints may be resumed only after verifying architecture, common initialization, asset hashes, optimizer and RNG state, learning rates, influence calibration and prior update schedule. Reuse requires measured replay and parity. Successful stages from this new study are always retained; recovery resumes from the last verified boundary.

## Bounded confirmation and architecture decision

After all runnable seed-123460 configurations reach pass 16, select at most one challenger from A3/A4/A5/A6/A8/A9/A10/A11. It must improve TUNE over A1 by at least 0.001 PD in that seed. A11 must additionally beat A10 and A12. Among eligible challengers, choose the highest TUNE score; exact ties favor fewer trainable parameters, then shorter measured inference time, then the lower ID. The 0.001 margin is an operational threshold for changing the architecture, not a statistical significance threshold.

Repeat A0, A1 and A2 at seed 123461. If a challenger was selected, repeat that challenger and its matching membership-rewired control at seed 123461. Where required, run the matching A13 at seed 123460 as well, completing the matched-control evidence for both seeds. If A11 is selected, also repeat A10 and A12 in the confirmation seed. No second challenger is tried if the first fails confirmation.

The direct reference qualifies for final selection only if A1 beats A0 and A2 at pass 16 in both development seeds. A challenger qualifies only if it beats A1, A0 and its own matched membership null in both seeds, with a mean A1 improvement of at least 0.001 PD across the two seeds. A11 additionally must beat A10 and A12 in both seeds. A qualifying challenger replaces A1. Otherwise retain a qualifying A1. If neither qualifies, select A0 and publish the failed program comparison. Report all scores and intervals, including negative results.

This is at most 21 development seed-by-configuration runs: thirteen initial configurations, one possible additional membership null, and up to seven confirmation runs. Changes are tested separately against A1 and are not stacked. A6/A7 also supply the propagation interaction contrast; predictive improvement and evidence specifically attributable to biological assignments are reported separately.

## Biological specificity and encoder dependence

These are analyses of the saved models and predictions, without additional architecture search.

Before reading new score arrays, freeze process-family memberships using the pinned source registry and Reactome top-level ancestry where available. Retain multiple family memberships and an unmapped group. For each group, report identity count, support, and paired correct-program gains over A0 and the matched null. Provide intervals for groups with at least ten evaluation identities; smaller groups remain explicitly descriptive. Show degree/coverage and response-magnitude strata to assess concentration of the gain. Treat family findings as exploratory and publish the full table.

At the fixed trained checkpoint, measure prediction changes after zeroing the process input and after zeroing the retrieved-response factor input, separately, while retaining the common control shift. These measure dependence at the trained weights. They do not replace separately trained standalone models. Record process-field energy inside/outside span(B), and whether that energy changes evaluated predictions.

Keep the existing AG and curated TF inputs auditable through registry-to-tensor lineage and module activity/gradient checks. Source-by-source retuning and new biological evidence acquisition remain outside this final pass.

## Final rebuild from raw inputs

After the architecture decision, freeze the selected configuration, loss, rank, basis-sharing rule, depth, optimizer schedule, 16-pass endpoint, preprocessing, teacher recipe and evaluation contract. Rebuild the complete RICO pipeline using the fixed raw Perturb-seq population and pinned external evidence sources. The existing benchmark split and 5,000-gene axis remain fixed.

| Stage | Rebuilt artifacts and boundary |
| --- | --- |
| Raw counts and cell metadata | Restore the pinned treated/control population and QC rules; verify identity and gene axes; recreate the evaluation truth separately from training inputs |
| FIT preprocessing and response coordinates | Recompute FIT normalization, control matching, the 210-dimensional response basis, response projections and donor values |
| Control prediction and shifts | Refit control-state representation, predictor and the frozen shift recipe using eligible FIT data |
| Canonical biological evidence | Recompile identifier mappings, family/CORUM/GO features, interaction features, curated TF and functional graphs, process memberships/groups, and AG/ABC region evidence from pinned source snapshots |
| FIT-learned identity features | Retrain the selected Family64 fusion and recompute all response-supervised feature transforms and normalizers |
| MIL teacher | Retrain the pinned selected teacher recipe from rebuilt FIT cell inputs; preserve its existing cell-selection policy; recompute final all-cell donor keys and FIT reliability |
| Predictor and process programs | Reinitialize and train the frozen selected architecture and all final controls using the rebuilt upstream assets |
| Evaluation and release | Seal checkpoint and prediction hashes, then score and publish every predetermined final run |

External pretrained resources such as GenePT and archived AG predictions remain versioned external evidence. Their snapshots and any unavailable model-weight provenance are disclosed. RICO's FIT-learned assets are rebuilt. Cached raw source bytes and deterministic intermediates created within this rebuild may be reused with verified lineage. Prior learned RICO checkpoints and fitted feature caches cannot substitute for rebuilding the corresponding learned stage.

The stage manifest must expand inherited preprocessing and teacher settings from their actual current receipts before execution. An older prose review is not authoritative for a changed setting. The existing current-asset manifest is stored beside this plan as `current_input_manifest.json` to identify the starting lineage. Source paths, versions, hashes, builder entrypoints, fit scope and outputs are recorded for every rebuilt node.

Run final pipeline seeds 123460, 123461 and 123462. Within each seed, share the freshly rebuilt upstream assets across the final model and its controls. Seed every stochastic FIT-learned upstream stage from a documented stream derived from that pipeline seed; deterministic source compilation may be shared. This exposes complete-pipeline seed variation, beyond predictor-only variation.

The final release trains four configurations per pipeline seed: selected model, matched A0 control, the selected model's matched membership-rewired control, and the established successful heterogeneous baseline. If A11 is selected, also rebuild and train A10 and A12, preserving the evidence attribution in the complete pipeline. If A0 is selected, use A0/A1/A2 plus the established baseline, with duplicate configurations removed. All receive the same 16-pass predictor budget and common objective coefficients. Report all three seeds and their mean/spread; a best seed is not the reported aggregate.

TUNE remains outside parameter fitting. After the final checkpoints and prediction hashes are sealed, open HOLD for the predetermined comparisons. The existing HOLD set has already influenced development and must be described as a development benchmark. A clean raw-input rebuild establishes provenance and reproducibility; it does not make those identities an untouched test set.

## Execution and publication

Every numerical stage is resumable and has a 90-second shell cap. Preserve CUDA residency within each stage, vectorized graph operations, the contracted decoder, TF32 disabled and one CPU thread. Use concurrency group `direct-mil-crossfit-rico-l4` with cancellation disabled. If a stage needs more time, shorten its checkpoint interval and continue the same state. The cap applies to a stage, not the whole study.

Before numerical launch, verify the shared-basis constraint and gradients, unchanged-route parity, paired initialization, optimizer coverage, degree-preserving rewires, bounds, FIT-only learned assets, donor exclusion and absence of HOLD outcome reads. Reproduce saved predictions after checkpoint restoration. An execution correction is documented and applied consistently to affected comparisons before outcomes are interpreted.

The repository release contains: frozen protocol and chosen configuration; source and raw-input manifest; complete ablation table and learning curves; three-seed final metrics; per-identity predictions/scores; biological-family and encoder-dependence analyses; mathematical methods; negative findings; runtime and memory; checkpoint/artifact hashes; environment and runnable rebuild entrypoints. Report the current shared-basis, rank and propagation findings with their actual matched controls and uncertainty.

Previously completed sparse routing and reduced-rank ridge initialization results remain in the paper's development evidence. Their tuning is closed for this study. Following this pass, work proceeds to the frozen raw-input rebuild and results release.
