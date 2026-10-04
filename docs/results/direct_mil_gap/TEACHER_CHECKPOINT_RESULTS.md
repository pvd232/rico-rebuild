# Teacher checkpoint audit and tuning results

**A checkpoint-design mismatch was found, but correcting it explains only part of the teacher-stage regression.** The frozen teacher used epoch 25. The preceding rebuild forced epoch 40 and swept only student duration. That comparison mixed input/teacher reconstruction with teacher training duration. The recorded scores were correct, but they were not a clean population-only estimate.

Matching teacher epoch 25 raises canonical HOLD from **0.586394053** to **0.586701119**: **+0.000307066**, recovering **12.9%** of the preceding canonical teacher-stage drop. The remaining matched-duration loss versus the Family64 reference is **0.002075196**. Across three seeds, epoch 25 improves mean HOLD over epoch 40 by **+0.000607938**.

## Implementation audit

The original `direct_mil_1500_clean_recovery.teacher_bank` function was executed directly on the exact rebuilt arrays. An observer saved checkpoints without changing training mathematics. Its epoch 40 parameters, teacher keys and every recorded FIT-LOO score matched the previous implementation exactly: **maximum error 0.0**. This rules out a discrepancy in the rewritten training loop on these inputs; it does not validate every upstream reconstruction choice.

The archived reference teacher metadata and model both record epoch 25. Its source teacher_keys.npy SHA256 is e3e36cb29c2544cf00d732bdd22c666cbc2c4736cb01d710972948a799ebedac, matching the immutable current teacher-key artifact. This is the actual reference checkpoint, not just the nominal 40-epoch training budget.

## Matched panel

All variants use the rebuilt response basis, donors, targets and Family64; the same PPI112 and frozen control branch; the same scorer and loss; and student epoch 16. The original-teacher reference retains its previously trained FIT-only keys. The four rebuilt-teacher variants differ only in teacher checkpoint duration.

| Variant | Canonical TUNE | Canonical HOLD | Mean TUNE, 3 seeds | Mean HOLD, 3 seeds |
|---|---:|---:|---:|---:|
| Rebuilt Family64 + original teacher25 | 0.365305202 | 0.588776315 | 0.364565431 | 0.588573651 |
| Rebuilt teacher10 | 0.365490875 | 0.584949249 | 0.365223662 | 0.585017517 |
| Rebuilt teacher15 | 0.364911699 | 0.586470954 | 0.364626149 | 0.585995256 |
| Rebuilt teacher25 — matched duration | 0.364933919 | 0.586701119 | 0.364322780 | 0.586524609 |
| Rebuilt teacher40 — prior full rebuild | 0.365214525 | 0.586394053 | 0.364379260 | 0.585916670 |

The Family64 reference is confirmed across student seeds: **0.588776315 / 0.589047788 / 0.587896850 HOLD**, mean **0.588573651**. That is a repeated result, not a claim about teacher-seed robustness: all three students use one shared original teacher.

**TUNE selects rebuilt teacher epoch 10**, both overall and among fully rebuilt candidates. It improves TUNE over the Family64 reference in all three seeds, but reduces HOLD in all three. Its mean TUNE is **0.365223662** and mean HOLD **0.585017517**, versus **0.364565431 / 0.588573651** for the reference. The Family64 reference was not selected on HOLD; the TUNE winner is recorded explicitly. No production default is modified by this diagnostic.

Teacher checkpoint tuning therefore does not recover 0.6 on HOLD. The next unresolved issue is why this changed teacher representation improves the selection split while degrading HOLD; that observation alone does not prove a data bug or identify the responsible upstream component. The historical descriptor recipe, control-state predictor and gene-shift regression were not reopened.

## Every completed arm

Primary HOLD uses the adopted historical-treated/current-controls truth. Step02 and Step03 are identical because no extra calibration is applied. Original-truth HOLD and recovered fraction use the original 0.574751385139 baseline and historical 0.602549948887 target.

| Arm | Student retrained? | TUNE PD | Step02 HOLD | Step03 HOLD | Δ vs paired Family64 | Original-truth HOLD | Original gap recovered |
|---|---|---:|---:|---:|---:|---:|---:|
| old_teacher_s123460 | Yes (checkpoint reused) | 0.365305202 | 0.588776315 | 0.588776315 | +0.000000000 | 0.576586284 | 6.60% |
| old_teacher_s123461 | Yes | 0.365397607 | 0.589047788 | 0.589047788 | +0.000000000 | 0.576930016 | 7.84% |
| old_teacher_s123462 | Yes | 0.362993484 | 0.587896850 | 0.587896850 | +0.000000000 | 0.575888365 | 4.09% |
| teacher10_s123460 | Yes | 0.365490875 | 0.584949249 | 0.584949249 | -0.003827066 | 0.572972396 | -6.40% |
| teacher10_s123461 | Yes | 0.366627358 | 0.584478331 | 0.584478331 | -0.004569457 | 0.572471556 | -8.20% |
| teacher10_s123462 | Yes | 0.363552752 | 0.585624971 | 0.585624971 | -0.002271878 | 0.573725228 | -3.69% |
| teacher15_s123460 | Yes | 0.364911699 | 0.586470954 | 0.586470954 | -0.002305361 | 0.574312562 | -1.58% |
| teacher15_s123461 | Yes | 0.366182448 | 0.585256650 | 0.585256650 | -0.003791138 | 0.573033518 | -6.18% |
| teacher15_s123462 | Yes | 0.362784301 | 0.586258165 | 0.586258165 | -0.001638685 | 0.574137249 | -2.21% |
| teacher25_s123460 | Yes | 0.364933919 | 0.586701119 | 0.586701119 | -0.002075196 | 0.574583037 | -0.61% |
| teacher25_s123461 | Yes | 0.365669797 | 0.586610768 | 0.586610768 | -0.002437020 | 0.574480037 | -0.98% |
| teacher25_s123462 | Yes | 0.362364624 | 0.586261940 | 0.586261940 | -0.001634910 | 0.574227628 | -1.88% |
| teacher40_s123460 | Yes (checkpoint reused) | 0.365214525 | 0.586394053 | 0.586394053 | -0.002382262 | 0.574243908 | -1.83% |
| teacher40_s123461 | Yes (checkpoint reused) | 0.365401413 | 0.586125442 | 0.586125442 | -0.002922347 | 0.573901067 | -3.06% |
| teacher40_s123462 | Yes (checkpoint reused) | 0.362521842 | 0.585230517 | 0.585230517 | -0.002666333 | 0.573169104 | -5.69% |

## Canonical diagnostics

| Variant | FIT coeff corr | TUNE coeff corr | FIT teacher cosine | Student stable rank | Student pair cosine | Query-only HOLD | Effective donors | Top1 donor mass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| old_teacher | 0.701976 | 0.616162 | 0.836245 | 6.783650 | 0.165281 | 0.545481 | 235.862 | 0.093043 |
| teacher10 | 0.702008 | 0.617117 | 0.843359 | 6.229688 | 0.112758 | 0.548204 | 213.555 | 0.097768 |
| teacher15 | 0.703814 | 0.615993 | 0.839031 | 7.438656 | 0.128324 | 0.547371 | 224.013 | 0.095104 |
| teacher25 | 0.703866 | 0.615737 | 0.838918 | 7.314323 | 0.157726 | 0.544442 | 233.751 | 0.091703 |
| teacher40 | 0.704133 | 0.615364 | 0.838938 | 6.713963 | 0.174277 | 0.540552 | 237.364 | 0.088933 |

Full per-epoch FIT/TUNE coefficient MSE and correlation loss, FIT identity loss, Family64 and query collapse diagnostics, donor entropy/concentration and family/response logit contributions remain in results.json. Privileged TUNE teacher alignment and identity loss are unavailable by design. Teacher checkpoint diagnostics include separate standardized coefficient MSE, decoded gene MSE, retrieval MSE and correlation loss.

## Provenance and verification

- [Actions 36301383781](https://github.com/pvd232/rico-rebuild/actions/runs/36301383781): success on mantra-rico-l4-regular-2.
- Executed commit: `14c132e81d00e1d27793c4790de6be2ad4602450`.
- All numerical work ran in Actions; no local training or scoring.
- FIT-only fitting; TUNE-only selection; no FIT+TUNE refit; all new-arm HOLD predictions and ranking frozen before HOLD evaluation.
- Fifteen saved prediction sets and all four teacher checkpoints replayed in a fresh process with maximum error 0.0.
- ViperCloud revision: `028200a748566f3d3096d3736bb230fdfef9c74180046c6cdf857d6e0c8024cf`. All 111 files verified, 671809153 bytes.
- Source arrays are pinned to the full response rebuild run 36296604190 and its Viper revision 2a03581f8c8ac5de6627da7a430f56f69197ea480636aa35f05968627e935195.
- Full artifacts: [teacher_checkpoint/teacher-checkpoint-36301383781-1](../../../reports/direct_mil_gap/teacher_checkpoint/teacher-checkpoint-36301383781-1).
- Protocol: [TEACHER_CHECKPOINT_PROTOCOL.md](TEACHER_CHECKPOINT_PROTOCOL.md).
- The previous full-rebuild report is retained with a link to this correction; its epoch 40 result remains a measured reference, not the isolated effect of population restoration.
