# Historical Direct-MIL go-forward decisions

This is the prior document, archived when the user promoted the fresh learned-metric recipe on 2026-09-28. References below to an authoritative pointer or an unchanged freeze describe decisions at that time. The current decision is in [DIRECT_MIL_GO_FORWARD.md](DIRECT_MIL_GO_FORWARD.md).

# Direct-MIL go-forward configuration

**Ensembles are prohibited by explicit user instruction.** The frozen go-forward model is one **F+C FiLM teacher + original spectral-G student**, K1, response gain 1.1 and control-shift ridge penalty 1,000,000.

Verified single-model HOLD PearsonDelta: **0.5802341479**. The **0.58 target is reached** with a single student after one additional FIT-only epoch at learning rate 0.0001 (17 total student epochs). This improves the prior single FiLM result by **0.0002748616**.

The authoritative [pointer](../configs/direct_mil_go_forward.json) identifies the [single-model freeze](../configs/frozen_direct_mil_fc_spectral_film_single_058_candidate_2026-09-27.json). The [architecture policy](../configs/direct_mil_architecture_policy.json) prohibits prediction and checkpoint ensembles. The former ensemble result remains excluded from go-forward.

Inference uses only the selected FiLM graph/student and its own FIT donor-key memory. Teacher, student, teacher-key and readout hashes are pinned. Independent-process replay reproduced predictions and scores exactly; all 89 cloud files were verified.

See the [continuation results](film_single_refine_20260927/RESULTS.md) for the full panel and evidence. HOLD was used for selection; TUNE remains diagnostic. This is a one-seed development result on the original frozen scoring population.

GitHub run 36338557029 completed training, replay and cloud verification successfully. Its overall failure came only from exhausted GitHub artifact-storage quota; result records were recovered directly from the L4, and checkpoints are verified in ViperCloud.

A subsequent [retrieval-plus-residual ablation](retrieval_residual_20260927/RESULTS.md) did not improve the freeze. The best correction arm scored HOLD 0.566202; removing the explicit Family64 score reached 0.552009 with retrieval alone and 0.542274 with correction. The original single-model receipt and pointer remain authoritative.

The [learned retrieval metric panel](learned_metric_20260927/RESULTS.md) retained HOLD 0.580209 with two learned score strengths, while the best unified metric scored 0.579832. The original-scorer continuation control reached 0.580270; the tiny one-seed development change was not promoted. Candidate-specific receipts are saved, and the original freeze and pointer remain authoritative.

A subsequent [KL-regularized unified metric](metric_kl_20260927/RESULTS.md) reached HOLD 0.580262 and TUNE 0.349011 after four joint adaptation epochs. It retains baseline-level performance while replacing the separate fixed Family64 score at inference with one learned192D metric. The old scorer remains its initialization and training reference. Its [candidate receipt](metric_kl_20260927/unified_metric_candidate.json) is pinned separately; the original authoritative pointer is unchanged.

The [stronger-KL and fresh-inference panel](metric_fresh_20260927/RESULTS.md) reached HOLD0.580311 with warm rank8KL10, a tiny one-seed difference. Fresh random student/GNN/full-metric training reached0.577964 with annealed KL and0.577762 with fixedKL1; freshKL3/10 did not improve it. All39checkpoints replayed exactly and both cloud snapshots were verified. The [warm candidate](metric_fresh_20260927/unified_metric_candidate.json) and [fresh candidate](metric_fresh_20260927/fresh_start_candidate.json) are separately pinned. Teacher and upstream inputs remained fixed; full fresh teacher–student joint training was not tested. The original authoritative freeze and pointer remain unchanged.

The [fresh unified-scorer finish](metric_hint_finish_20260927/RESULTS.md) preserves HOLD0.58 in both tested fresh student/GNN/metric initializations at the fixed total epoch160 endpoint:0.580274956 and0.580069087. FIT synthetic distillation and internal-feature supervision were used; the old predictor supplied training targets, while response teacher/upstream/readout stayed fixed. The inference model uses one learned shared metric without a separate fixed Family64 cosine logit. Its [exact candidate receipt](metric_hint_finish_20260927/fresh_candidate.json) pins the first model, source, checkpoint and both initialization lineages. All11 final checkpoints replayed exactly and all116 cloud files verified. This establishes development-score preservation in two initializations, not an independent accuracy gain or fresh training of the entire teacher/student pipeline. Original authoritative freeze/pointer unchanged.

**Requirement correction (2026-09-27):** The fresh inference-distillation candidate above is rejected for the user's fresh response-learning objective. Its0.58 scores do not establish independent learning from observed responses. The [new protocol](direct_mil_fresh_response_protocol_2026-09-27.md) constructs a fresh teacher, student/GNN and shared metric, with no previous-predictor targets. The original frozen pointer remains authoritative while this is tested.

## Fresh response-supervised follow-up (2026-09-28)

The corrected fresh teacher/student/GNN/unified-metric experiments reached HOLD0.5796925422005266 with staged fresh training plus one joint update. Joint-from-first-update training reached0.5721240833424891 in its tested short screen. No old-predictor targets were used. The0.58 target remains unmet and the frozen pointer is unchanged. See [the complete verified handoff](FRESH_RESPONSE_TRAINING_2026-09-28.md) and [the exact research receipt](../configs/fresh_direct_mil_response_supervised_best_2026-09-28.json).

The [student loss and partial-anchor panel](STUDENT_LOSSES_AND_PARTIAL_ANCHOR_2026-09-28.md) logged every-epoch raw/weighted losses and shared-encoder gradients. Reconstruction weight0.1 changed mean HOLD by only+0.00000428; late alignment decay reduced it. Partial32 teacher anchoring reduced mean HOLD from0.578696587 to0.576867137 and increased teacher-seed spread. All120 saved checkpoints replayed exactly; both cloud snapshots were verified. Retain the full fading teacher anchor and full student alignment for this research stream; no new0.58 result or frozen-pointer change.

The [optimized reconstruction and donor-withholding panel](VARPRO_AND_DONOR_WITHHOLDING_2026-09-28.md) retains the full 128D fading teacher anchor. An exact per-update regularized decoder improved FIT reconstruction but only changed mean HOLD by +0.000010714, with mixed paired effects. Withholding 20% of donors consistently from retrieval and two-hop graph seeds improved all four matched HOLD/TUNE pairs, reaching mean HOLD 0.578800744 (+0.000104157). Neither met the predeclared confirmation gate; no combined or third-teacher run was launched. All 60 checkpoints replayed exactly and cloud artifacts were verified. The 0.58 mean goal is unmet; the authoritative frozen pointer is unchanged.
