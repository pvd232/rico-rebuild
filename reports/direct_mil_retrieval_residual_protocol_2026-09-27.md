# Single-student retrieval and residual correction

User-authorized short experiment following the frozen single FiLM model (HOLD 0.5802341478686899). Ensembles remain prohibited. The original go-forward pointer is retained during this exploratory panel.

## Question and comparisons

Can a jointly trained coefficient correction, conditioned on the student's query and retrieved response, improve prediction and recover the explicit Family64 similarity contribution?

The panel is a matched 2x2: Family64 score weight 4 or 0, correction head absent or present. All four arms start from the same frozen epoch-17 GraphStudent, use the same minibatch order, and learn a positive retrieval temperature initialized at 0.2. Epochs 1, 2, 4 and 8 are evaluated. The untouched frozen model and immediate Family64-score removal are separately replayed at epoch 0. There are 18 total evaluations and one active student per evaluation.

This is a warm-start adaptation experiment. It does not determine the optimum achievable by training a family-free model from scratch.

## Forward pass and loss

The original graph/student supplies normalized query q128. Retrieval logits are cosine(q, frozen_teacher_key)/temperature plus family_weight*cos(Family64_query, Family64_donor). The same callable serves FIT training and inference. FIT self-donation is masked; the copied graph also excludes the query response from its local seeds.

Retrieved coefficients m210 are the softmax-weighted sum of raw FIT donor coefficients. The correction receives concat(q128, standardize_FIT(m210)), maps 338 to128 with SiLU and LayerNorm, and maps128 to210 standardized correction coordinates. Its final layer starts at exactly zero. Multiplication by FIT coefficient standard deviations yields delta in original coefficient units. Final coefficients are m+delta. The query target is used only in losses and never as correction input.

All arms use L(final)+0.25*L(retrieved)+(1-cos(query,teacher_key))+0.01*mean(delta_z^2), where L is raw coefficient MSE plus0.2*(1-coefficient correlation). In correction-free arms delta is zero. Thus the retrieval-only controls also receive the same combined response-loss weight. This differs from the frozen model's historical loss and is controlled by the matched continuation arm.

Fresh AdamW: graph/student LR0.0001; correction LR0.001; log-temperature offset LR0.001. Weight decay0.0001 except temperature0; batch128; gradient clipping5. Seed123460; shuffle seed123489. One positive temperature is shared across queries. No separate calibration sweep.

Teacher, donor keys/values, input features, graph topology, response decoder, predicted controls, response gain1.1, shift ridge1000000, and original scoring truth remain fixed. The 0.58 checkpoint's entire input-hash contract is checked before training.

## Diagnostics, review and completion

Before training: verify parent hashes, replay frozen coefficients and gene predictions, verify zero-head equivalence, check zero self-donor weights, and require finite nonzero gradients for the encoder, head and temperature. Each checkpoint records final and retrieval-only HOLD/TUNE, effective donor count, temperature, correction magnitude, and per-term FIT loss.

Review confirmed: no target enters the correction input; copied graph seeds preserve the inherited FIT query exclusion; temperature is positive; correction zero initialization preserves the parent forward pass; the student and correction are trained jointly; the teacher and donor values remain frozen. The inherited upstream FIT descriptors are not fully cross-fitted, as in the parent. No stronger leakage or independence claim is introduced.

A separate process reloads the saved inference context and every checkpoint, reconstructs the shift from saved readout weights, and verifies prediction arrays and scores. ViperCloud publication follows successful replay and verifies all uploaded files. GitHub artifact upload is omitted because the repository quota was exhausted; GitHub step logs/summary and ViperCloud carry results, with small JSON receipts recovered over SSH for the repository report.

HOLD is a repeatedly used development criterion, with TUNE diagnostic. Report all four arm comparisons and retain the frozen baseline if the new model does not improve it. No multi-seed or independent-test claim will be made.
