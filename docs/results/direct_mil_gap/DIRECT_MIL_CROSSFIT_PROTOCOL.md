# Targeted Direct-MIL cross-fitting sprint

Status: runner availability and local Google Cloud authentication restored on 2026-09-27. Begin with Actions artifact verification and exact baseline replay; no numerical experiment has yet completed for this tranche.

## Immutable reference

Use `archive/configs/frozen_direct_mil_modern_family_candidate_2026-09-27.json`, executed source `c024b25d2a92b511161f4e95361f19fe298a43d7`, run `36307344349`, Viper revision `e7676f01836e4f1777d86a03ecfff50f723dea34beb5be55a8556ea5f5c8a862`.

Canonical seed123460: TUNE0.36710138238318596, HOLD0.5856209257676315. Three-seed mean TUNE0.3662014496671607, HOLD0.5873194526369344. These use historical-treated/current-controls truth. They are distinct from the immutable original0.574751 baseline under the original evaluation truth.

Student input: modern-source historical family144 + interaction32. Teacher: rebuilt current architecture, epoch10. Student: epoch16. Separate donor family similarity: current rebuilt64. Scorer: T0.20, family weight4, all available training donors. Control programs, cluster predictor, predicted control20/ctrl19, and alpha10000 gene shift stay frozen. No production default changes.

Require fresh-process prediction parity against the selected canonical checkpoint and saved predictions before changing fitting. Stop if the baseline does not replay. Restoring exact cloud artifacts is allowed; approximate reconstruction of the frozen reference is not.

## First probe: response-path cross-fitted calibration

Hypothesis: self-donor-excluded FIT predictions remain optimistic because their student, teacher and supervised descriptors saw the same FIT perturbations. A calibrator fitted to those predictions may learn corrections inappropriate for deployment. This is a hypothesis, not an established explanation of the failed calibration.

Use three fixed, balanced perturbation folds inside the1427 FIT rows; partition seed20260927. A perturbation and all its treated cells belong to the same fold. TUNE and HOLD are never used as training rows. Canonical student/teacher seed123460; shared biological encoder seed51. Retain fixed teacher10/student16/shared180 epoch counts. Do not add an epoch sweep.

For each held-out FIT fold, rebuild from the other two folds:

- The response210 SVD/decoder/coefficient projection and targets.
- The teacher response64 projection/scaling and its cell inputs.
- The response-supervised current Family64 conditioning/similarity branch.
- The modern five-block descriptor, including supervised shared encoder, response ridge, missing-row completion, PCA/scaling fitted only on the training fold.
- Teacher, student and donor memory; exclude every held-out perturbation from all response-supervised training and donor values.

External pretrained models/raw biological inputs can be reused. The closed control branch is conditioned on its existing frozen outputs, not retrained. Therefore this is response-path cross-fitting conditional on the fixed control system, not a claim that the entire control pipeline is cross-fitted.

Do not approximate new teacher cell projections by inverting old64-D bags: that projection is lossy. Use pinned raw FIT cell residuals or reconstruct their projection from pinned treated/control inputs using the unchanged transport/control contract. Record the exact cell IDs and fold membership.

Decode each fold’s predictions to gene space using its own fitted decoder. Only after these Step02 predictions are frozen, map them into a common full-FIT coefficient frame for readout features. That common frame belongs to the FIT-trained calibrator and must never feed back into a held-out-fold Step02 model. Persist the mapping and verify gene-space replay. Reconstruct route16 from FIT only.

Cross-fitting reduces each fold’s donor pool to approximately951. Record the resulting prediction scale, entropy and error distribution. The first test applies the resulting readout to the exact full-FIT selected model; this leaves a training-size mismatch and must be stated. Do not interpret a negative first test as disproving every possible cross-fitting strategy.

## Small fixed readout panel

Reuse each set of predictions; no per-readout MIL retraining.

| Arm | Features | Residual ridge alpha | Shrink | Gene slope |
|---|---|---:|---:|---|
| Frozen reference | None | — | — | None |
| OOF historical form | coeff210 + frozen control20 | 1400 | .58 | ridge10, clip[.75,1.35] |
| OOF no slopes | coeff210 + frozen control20 | 1400 | .58 | None |
| OOF routes16 | coeff210 + route16 + frozen control20 | 1400 | .58 | None |
| OOF stronger ridge | coeff210 + frozen control20 | 14000 | .58 | None |
| OOF lower shrink | coeff210 + frozen control20 | 1400 | .20 | None |
| OOF coefficients only | coeff210 | 1400 | .58 | None |
| OOF slope only | No residual ridge | — | — | ridge10, clip[.75,1.35] |

The earlier in-sample historical-form calibration is a saved comparator, not a fresh sweep. No combinations of the above hyperparameters beyond these declared arms.

Freeze the complete canonical TUNE ranking, fitted states and HOLD prediction hashes before scoring any new HOLD arm. Report HOLD for every completed arm, even if the branch is terminated.

## Gates and next probe

1. Stop on failed provenance, split-disjointness, finite-value or exact baseline replay gates. Infrastructure failures do not count as negative scientific results.
2. If no canonical arm improves TUNE by at least0.0002 versus the frozen reference, stop this calibration recipe without a wider penalty/route/epoch search. A positive gain below this threshold is “below the promotion threshold,” not “negative.”
3. If it clears that gate, confirm only the winner and baseline at seeds123461/123462; reuse fold-specific source/teacher artifacts. Select on mean TUNE across all three seeds. Report all three HOLD values. No individual-seed or HOLD selection.
4. If calibration fails the gate or confirmation, increment to the historical teacher contract. First recover the precise conditioning channels, cell representation, architecture and loss from the archived source/artifact lineage. The modern-teacher exact replay does not establish historical equivalence.
5. Commit that teacher probe’s exact differences before training. Start with one matched canonical test per unresolved conditioning/cell-input component and one joint arm only if they are architecturally coupled. Keep rebuilt response targets, student descriptor, controls and training budgets fixed. Stop or confirm using the same TUNE gate; avoid a teacher hyperparameter grid.

## Required records

Per arm: source commit, Actions run, Viper reference, input hashes, fold assignment hashes, training-row/cell IDs, checkpoint/readout hash, prediction hashes, selected configuration, FIT/TUNE coefficient correlation and loss terms, TUNE PD, Step02/Step03 HOLD PD, query-only HOLD, identity rank/cosine/alignment and donor entropy/concentration/logit contributions. Preserve current and original scoring-truth metrics separately. Unavailable diagnostics must be marked unavailable.

Legality: FIT fitting=yes; TUNE selection only=yes; FIT+TUNE refit=no; new-arm HOLD response truth before freeze=no. Numerical execution only through GitHub Actions on the authorized NVIDIA L4. Each expensive phase writes resumable artifacts and has a bounded Actions job; inspect the initial fold before completing the remaining two. Do not start another fold after a concrete implementation or resource failure until it is resolved.
