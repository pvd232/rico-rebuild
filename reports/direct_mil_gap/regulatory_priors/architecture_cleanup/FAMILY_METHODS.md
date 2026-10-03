# Family64 replacement protocol

This study follows the frozen architecture and its contribution factorial. No Family64 replacement performance result is available at registration. The initialization remains response-only with zero terminal channels. Neither architecture selection nor replacement selection uses HOLD.

## Typed biological encoder

Binary, outcome-independent incidence connects 2,057 episode-axis genes to 676 HGNC gene groups, 5,628 directly annotated UniProt GO terms and 881 CORUM complexes. GO parents are not expanded. CORUM uses the binary membership incidence preserved in the declared mechanism graph, with original complex identifiers. Source hashes, mapping axes, coverage and preparation choices are in `biological_inputs.receipt.json`. All catalog-to-episode translations are checked against explicit split roots.

Each type has trainable 64-dimensional annotation embeddings. Each gene receives the mean embedding of its memberships, plus a coverage indicator for each type. A 195 → 128 → 64 SiLU fusion and LayerNorm produces its biological representation. Missing annotation types contribute zero messages and a zero coverage bit. There are no per-gene ID embeddings, disambiguation hashes, response-fitted membership projections, old predictor checkpoints, matching losses or distillation targets. Encoder initialization is fresh and isolated from the baseline random streams.

The student, teacher and control predictor own independent encoders with this same structure. Their weights are not shared. The student and teacher encoders train through their respective FIT objectives. Each response training pass has the same teacher update schedule as the clean baseline: 25 initial teacher epochs and one teacher epoch after every predictor pass.

## Removed dependencies

The student uses live biological64 + retained Interaction112 for both its query network and retrieval identity. Graph proxy similarity is recomputed from the live biological representation, standardized using FIT genes and row-normalized. For each gene in each query graph, the top 16 eligible FIT donors are weighted by softmax at temperature 0.18. Query and withheld response donors are excluded. Donor selection is discrete; the selected similarities and proxy mixtures are differentiable. Observed eligible FIT seeds remain exact. Full-FIT reconstruction graphs refresh with the same current representation on every objective.

Teacher conditioning replaces its old Family64 block with its own live biological representation. The Interaction112 and control64 blocks remain. Response-derived teacher anchors are independent of Family64 and are retained.

A fresh control encoder and distribution MLP (64 → 256 → 256 → 64, SiLU, LayerNorm, dropout 0.1) predict observed control-cell cluster frequencies. FIT KL is optimized for 400 epochs using AdamW, learning rate 0.0003 and weight decay 0.0001; TUNE control KL selects the checkpoint. This matches the historical control-head training budget, with added trainable membership pooling and gradient clipping at 5. Only observed FIT/TUNE cluster targets are used. Frozen FIT-derived centroids and the cluster decoder are declared inputs. The expression shift is refitted from observed FIT control means to FIT truth minus matched response with ridge penalty 100 and an unpenalized intercept. The selected fresh control predictor is then frozen during response training, preserving the modular control design.

Old main and control Family64 coordinates, projection targets/frames, fitted control weights, control probabilities and expression shifts are removed from the candidate's dependency state. Candidate inference stores the raw incidence schema, new control outputs/weights and FIT shift fit. Control selection targets are not checkpoint inputs. The original declared prepared payload is still an external input, but its Family64 fields do not enter the biological path. Tests poison those fields to detect accidental reuse.

## Matched comparison and decision

After step 7 freezes the architecture and step 8 completes its factorial and independent confirmations, train the prepared-Family64 baseline, biological replacement and a shuffled-membership control freshly with seed 123464. Predictor budget is 32 passes, minimum 16. Following the user-requested amendment at 17:14 Eastern, plateau patience is three with a minimum meaningful TUNE PD gain of 0.0001 and a minimum of 16 passes. The registered four consecutive matched-budget deficits of at least 0.003 PD plus stalled improvement remain a separate negative termination rule. Learning-rate decay remains tied to 32 passes. Budget exhaustion is not convergence.

The shuffled control jointly permutes complete membership profiles across genes using seed 672031. It preserves type vocabularies, incidence column counts and cross-type profiles, but not each gene's annotation degree. This tests annotation-to-gene alignment; it is not a degree-matched biological-specificity test. All three encoder instances use the same permutation.

The real replacement is compared with the matched prepared baseline; real versus shuffled is reported separately. Existing paired TUNE decision rules apply: mean gain at least 0.0005 PD with a positive 95% paired bootstrap lower bound; a borderline positive mean triggers a second fresh matched seed. The second seed is 123461, and only a positive matched effect qualifies. Every arm, including negative arms, is retained. HOLD is descriptive development evidence only. Independently confirm the baseline and real replacement through VIPER before reporting verified completion; shuffled candidate evidence is retained too.

## Remaining prepared and modular components

This removes supervised Family64 from the four identified active paths. It does not establish a fully end-to-end raw-input model. The fixed FIT response basis and response/cell projections, Interaction112, GenePT text, compiled graph topology/evidence, FIT cluster construction/decoder and frozen modular control fit remain explicit dependencies. Replacing these requires further declared-input work and matched studies; they must not be concealed by the Family64 result.

## Validation gates

CPU contracts check typed encoder gradients, strict state replay, shuffled incidence preservation, explicit gene axes, withheld/query exclusion and poisoned legacy-state invariance. Full-data CUDA checks both real and shuffled arms, fresh control fitting, teacher and predictor encoder gradients, the complete 128-query objective, fixed basis, exact inference reload and poisoned legacy inference invariance. A separate declared-file VIPER run and independent same-seed confirmation are required; passing tensor tests alone does not establish orchestration parity or performance.

User clarification at 17:14 Eastern: plateau patience is **3** passes. A CPU-only diagnostic worker also records HOLD PD for every completed arm at its TUNE-selected checkpoint, including historical arms. It reads the already cloud-backed evaluation predictions, preserves their exact reference, and cloud-verifies each diagnostic. HOLD does not enter stopping, checkpoint selection, branch selection, or the comparison controller. These are selected-checkpoint diagnostics, not a per-pass HOLD trajectory.

## No-minimum amendment — October 3, 17:40 Eastern

The user explicitly removed the 16-pass minimum. New response-training arms use minimum_passes=0, patience=3, maximum=32, and meaningful TUNE PD improvement >0.0001. A flat curve can stop at pass 4 (one initial observation plus three nonimproving passes). This supersedes all earlier minimum-16 statements. TUNE alone governs stopping/checkpoint selection; HOLD remains diagnostic. Completed receipts retain their actual configurations. The in-flight S4_loading_real publisher finishes its existing configuration because its training loop has no safe live policy-update hook; subsequent arms and the Family study have no minimum. The LR schedule and separate teacher/control fits are unchanged. Historical curves are audited for identical checkpoint selection before reuse; no completed arm is rerun solely to shorten its recorded budget.
