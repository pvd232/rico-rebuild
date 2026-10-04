# Joint process-activity integration, 2026-09-30

**Scope correction:** this experiment also omitted the AG regulatory region graph. Its integration claim applies only to the heterogeneous gene predictor. It does not establish integration with the requested AG graph.

Subsequent implementation: [DIRECTED_ACTIVITY.md](DIRECTED_ACTIVITY.md) documents explicit directed state updates and the completed GitHub Actions comparison. This page records the preceding annotation-encoder experiment and its original limitations.

The typed Reactome/CORUM/MitoCarta process graph existed. The earlier trainable activity prototype used signaling paths and had a nearly silent input projection. This experiment implements and trains a process-derived feature encoder inside the shared heterogeneous predictor. Its intervention-to-process exposures are fixed by the compiler; learned parameters embed and pool those exposures. The module does not yet learn or execute directed activity-to-activity state transitions. The full directed causal activity model discussed with the user remains unfinished.

**The integration works; useful generalization has not been demonstrated.** A fixed three-update comparison of continued hetero, real process evidence and coverage/scale-matched shuffled evidence completed in **38.485 seconds** on L4, including context preparation, diagnostics, evaluations and checkpoint saves. Each model arm took about eight seconds after shared preparation. No longer training run was launched.

## Implemented model

The compiler reads the canonical, checksum-verified process artifacts. It evaluates every relevant physical witness, preserving required-component versus alternative-member logic before parameter sharing. Required subunit deletion uses maximal component loss; alternatives use the fraction of annotated alternatives affected. Equal availability of alternatives is an explicit modeling assumption, not a measurement. Unmapped alternatives stay in the denominator. Positive stoichiometry does not change the binary deletion exposure; stoichiometry, modified states and compartments remain in the source archive and are not simulated here.

Six supported semantic channels remain distinct: catalyst loss, activator loss, inhibitor loss, reaction-input participation, CORUM membership and mitochondrial-process membership. The seventh channel for unknown control is retained in the implementation but has no sufficiently FIT-supported groups in this artifact. Membership alone does not imply essentiality, and reaction participation does not establish a catalytic or expression sign. Multiple control exposures are summarized within their channel; their kinetic combination is not known.

There are **2,162 active processes**, sharing **1,258 parameter groups**. Groups share a learned program only when their FIT exposure vectors match within the same semantic role, to six decimal places. Each active typed column requires at least three FIT interventions. Original process identities and group membership remain in `process_parameter_groups.jsonl.gz`; the model does not claim those activities are biologically identical. Unseen or weakly supported activities do not receive independent expression programs.

The learned program has rank 64 and enters the shared student's first hidden layer. The whole existing backbone, student and retrieval scorer remain trainable. There is no target constructed from baseline errors. The process module has **96,904 trainable parameters**. Rank 64 is a capacity choice for this diagnostic; preservation of all useful process information at that rank has not been established.

This implements intervention → typed process exposure → learned shared prediction effects. It does **not** yet simulate reaction fluxes, propagate along all reaction-product/activity links, use compartment-specific dynamics or incorporate the pending stress/eCLIP/GO-CAM/Metabo additions. Downstream effects are learned from FIT. Those limitations matter when interpreting the word “activity.”

Architecture audit: the present forward pass pools process embeddings into one rank-64 vector, projects that vector into the shared student's hidden space, normalizes it and adds the bounded contribution. There is no process-to-process update in this forward pass. Reaction/controller roles affect compiled exposures and role-specific mixing, but reaction outputs and downstream activity dependencies are not traversed. Source acquisition alone cannot supply this missing computation; the model must explicitly consume the supported directed dependencies. Joint optimization of the existing backbone is implemented and verified, while causal activity propagation is pending.

The normalization policy also removes most learned message-magnitude variation, retaining direction, a fixed per-query exposure-strength factor and one learned global gain. Thus the 2% initialization and 10% cap are provisional architectural restrictions, not empirically established biological calibration. The rank-64 pooling and these magnitude restrictions both need a specific test before treating this representation as adequate.

## Coverage and bounded scale

| Split | Total | Active process input | Previously disconnected now receiving input | Changed profiles in null |
| --- | ---: | ---: | ---: | ---: |
| FIT | 1,703 | 1,210 | 831 / 1,241 | 1,157 / 1,210 |
| TUNE | 82 | 70 | 48 / 57 | 63 / 70 |
| HOLD | 272 | 221 | 169 / 213 | 207 / 221 |

These counts are supported process inputs, not proven causal routes to expression. They are lower than raw assignment coverage because typed role-specific FIT support and physical composition must survive compilation.

The frozen calibration statistic is the median original FIT preactivation norm, **27.8761**, using all 1,703 FIT identities. Initially, each covered process message has 2% of this norm, multiplied by its known exposure-strength factor (at most one). A learned scalar caps the contribution at 10% of that fixed reference. Program rows have norm at most one, the projection has Frobenius norm at most one, semantic mixtures are normalized, and the final message direction is normalized. This prevents the earlier unconstrained product-of-projections amplitude mechanism. It does not establish that the chosen 2% or 10% is optimal.

The null reassigns complete process profiles within each split and exact semantic-channel coverage mask. It is not a global process-label permutation that a learned decoder can undo. Every query retains its covered/uncovered status, role-coverage mask and starting contribution norm, including weak alternative-member exposure strength. Some profiles remain identical because they are unique within a stratum or because exchanged rows have identical process assignments; counts are disclosed above. Per-query process degree is not exactly matched, although the profile distribution is preserved within each stratum.

All exposure matrices, model parameters, mapping indices and readout constants reside on CUDA during optimization. Episodes are prepared before updates. The added forward path consists of batched matrix multiplication, indexing and reductions, with no host transfer. Logging and result export synchronize intentionally. The real exposure matrix is 10,350,824 bytes; maximum allocated CUDA memory for the full experiment was **3,713,946,624 bytes** (~3.46 GiB).

## Matched comparison

All arms start from the same successful seed-123460 epoch-16 heterogeneous checkpoint and its Adam state. Minibatches, donor hiding, augmentation RNG, shared trainable parameters and learning rates match. The initial process parameters match between real and shuffled arms. Three batches of 128 supervised FIT queries are used, alongside the inherited full-FIT reconstruction term in every update.

The gene-Pearson term uses the deployed gain-2, shift-100, temperature-0.975 readout in every arm. Coefficient loss, teacher alignment, metric regularization and reconstruction remain inherited. Thus continued hetero is the relevant control; it also experiences the prediction-readout correction. No TUNE/HOLD outcome was used for calibration, sharing, optimization or checkpoint selection. HOLD remains development evidence given earlier use in the project.

| Arm / checkpoint intervention | FIT monitor PD | TUNE PD | HOLD PD |
| --- | ---: | ---: | ---: |
| Original hetero checkpoint | 0.422284310 | 0.662507761 | 0.618852721 |
| Continued hetero, 3 updates | 0.422795982 | 0.662518681 | 0.618729931 |
| Real process evidence, 3 updates | 0.422879863 | 0.662546686 | 0.618749086 |
| Real checkpoint, process input disabled | 0.422796302 | 0.662519118 | 0.618730631 |
| Shuffled process evidence, 3 updates | 0.422906431 | 0.662416654 | 0.618764434 |
| Shuffled checkpoint, process input disabled | 0.422796212 | 0.662518487 | 0.618728896 |

FIT monitor uses the same 128 ordinary leave-one-out queries throughout, without the augmentation used in training. It is not full-FIT performance. Disabling is a checkpoint intervention with all learned weights retained, not retraining an absent branch.

Real minus shuffled is **+0.000130032 TUNE / −0.000015348 HOLD**. Crucially, the initial random, nonzero branch already produced **+0.000129657 / −0.000025270**. Training changed those contrasts by only **+0.000000375 / +0.000009922**. The TUNE difference therefore cannot be presented as evidence of learned biological usefulness.

Disabling the real branch reduces TUNE by 0.000027568 and HOLD by 0.000018455. HOLD predictions change by RMS **0.000245457** in the current prediction units. This establishes nonzero readout sensitivity; the small score effects and tiny learning budget do not establish useful generalization. Both the real and shuffled checkpoints remain below the original epoch-16 HOLD score, as does the matched continuation.

## Gradients and loss pressure

The student, heterogeneous layers, scorer and process parameters all receive finite nonzero gradients. Maximum total gradient norm is **0.180934**, below the clipping threshold of 5. The real process-program gradient norm is approximately 0.0010, projection gradient 0.0149–0.0159, channel-logit gradient 0.000089–0.000102. Shared parameter update norms are approximately 0.1476 in all arms.

Signed pressure below is `−d(loss)/d(gain_logit)` at the first real-arm step: positive values favor increasing the gain under gradient descent.

| Loss | Signed pressure |
| --- | ---: |
| Coefficient | +0.000000743 |
| Evaluated gene-Pearson | −0.000004402 |
| Teacher alignment | −0.000095071 |
| Reconstruction | −0.000000534 |
| Metric regularization | 0 |

Here, teacher alignment pushes the newly initialized process contribution **down**, about 21.6 times the local gain pressure of gene-Pearson. The evaluated gene objective also favors shrinking it. This is consistent with rejecting an initially random perturbation to a trained representation; it does not establish that teacher alignment prevents the model learning useful process effects. Actual Adam gain-logit updates are negative in all three real steps. The contribution fraction changes from 0.0200000 to **0.0199876**; there is no amplification in this check.

## Verification and remaining work

Seven semantic tests passed, including required-versus-alternative composition, typed edges/signs, FIT self-exclusion and null role-coverage preservation. The successful run verified the original checkpoint's scores, exact initial coverage/scale matching, complete optimizer coverage, joint updates, finite gradients, projection bounds and prediction sensitivity.

The first attempt stopped at the scale assertion before process training: a normalization floor of `1e-4` attenuated 22 weak-input rows. Lowering that numerical floor to `1e-8`, while retaining the separately bounded exposure strength, restored the intended scale contract. The failed attempt and its baseline-only results are archived in `process_joint_v1/failed_scale_check/`. Its remote invocation took 30.54 seconds; the corrected experiment took 38.485 seconds inside Python. The retry changed numerical handling, not a setting chosen from held-out scores.

The next learning experiment should use a predeclared short budget that lets the process program actually learn, compare real and matched-null evidence, and examine changes from their own initial checkpoints. This integration check does not justify choosing a new model or declaring a failed biological hypothesis. No additional hyperparameter sweep was performed.

Prior acquisition remains targeted: GO-CAM for missing activity links, K562 eCLIP for RNA-target assignments, curated machinery-to-stress connections for downstream coupling, and Complex Portal for missing composition/function detail. Metabo remains included, starting with allosteric, receptor and transporter layers while measuring overlap with Reactome. These sources were not imported during this model check. Strict external-response split handling and the inherited DepMap information-regime audit remain as recorded in the prior specification. Current Family64 remains Joung-free.

## Reproduction and artifacts

- `tools/compile_process_interventions.py`: response-free semantic compiler and matched null.
- `src/rico/domain/joint_process_activity.py`: bounded CUDA process module and joint core.
- `tools/probe_joint_process_activity.py`: capped three-arm experiment.
- [Complete measured results](../../../../archive/reports/direct_mil_gap/regulatory_priors/process_joint_v1/comparison.json), [score contrasts](../../../../archive/reports/direct_mil_gap/regulatory_priors/process_joint_v1/score_contrasts.json), [compiled inputs](../../../../archive/reports/direct_mil_gap/regulatory_priors/process_joint_v1/process_interventions.npz), [compiler receipt](../../../../archive/reports/direct_mil_gap/regulatory_priors/process_joint_v1/intervention_receipt.json), [process parameter groups](../../../../archive/reports/direct_mil_gap/regulatory_priors/process_joint_v1/process_parameter_groups.jsonl.gz), [per-perturbation scores](../../../../archive/reports/direct_mil_gap/regulatory_priors/process_joint_v1/per_perturbation_scores.npz) and [run log](../../../../archive/reports/direct_mil_gap/regulatory_priors/process_joint_v1/run.log).

Remote experiment directory: `/home/machina/rico-controlstate-stopping-experiment/regulatory_activity_pilot/20260930_process_joint`. It retains `hetero_continuation.pt`, `real.pt`, `shuffled.pt`, including optimizer states, and the isolated `runtime/src` used for the run. The comparison receipt records compiler-input, original-checkpoint, module and runner hashes. TUNE/HOLD score-array rows follow the split perturbation axis in the compiled input; FIT monitor rows follow the first CUDA-seeded training minibatch (generator seed 142161).

Compile with `python tools/compile_process_interventions.py --assets PROCESS_GRAPH_DIRECTORY --out EXPERIMENT_DIRECTORY`. On L4, use the isolated runtime and `timeout 90s python -u probe_joint_process_activity.py --assets EXPERIMENT_DIRECTORY --checkpoint ORIGINAL_HETERO_MODEL --steps 3`. All model inputs must be restored from the pinned project assets.
