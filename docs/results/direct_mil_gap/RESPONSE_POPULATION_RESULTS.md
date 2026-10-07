# Restored treated population: response-only results

**The response-population reconstruction improves all three seeds. Mean TUNE selects the rebuilt response basis and donor values with the original student checkpoint retained.** Canonical HOLD is **0.587778635**, up **0.002581818** from the agreed **0.585196817** baseline. Three-seed mean HOLD is **0.587511881**, up **0.002492376**. Ctrl19, the existing cluster predictor, its predicted controls, matched-control means, the alpha 10000 gene-shift regression, Family64, PPI112, teacher keys, scorer and epoch 16 are unchanged.

Canonical [Actions run 36291627460](https://github.com/pvd232/rico-rebuild/actions/runs/36291627460) executed commit `10654acbe362bfc5f1717653fb64126946dfc2a5`. [Seed confirmation 36291936229](https://github.com/pvd232/rico-rebuild/actions/runs/36291936229) executed `6d870698e56e971481890b01dbbe0e446674e415`. Both succeeded on the NVIDIA L4. No experiment ran locally. The [protocol](RESPONSE_POPULATION_PROTOCOL.md) was committed before each stage.

## Canonical single factors and declared interactions

All primary scores use historical treated cells/current controls for FIT, TUNE and HOLD. Remaining-gap recovery is `(arm HOLD - 0.5851968170946921) / (0.6084864347447181 - 0.5851968170946921)`. The final column uses the original current evaluation truth for continuity; it is not the selection metric. Step03 equals Step02 because no new calibration was fitted.

| Arm / changed component | Retrained? | TUNE PD | Step02 HOLD | Step03 HOLD | Gain vs agreed baseline | Remaining gap recovered | Original-truth HOLD |
|---|---|---:|---:|---:|---:|---:|---:|
| Agreed baseline | No | 0.363116925 | 0.585196817 | 0.585196817 | +0.000000000 | 0.00% | 0.575580447 |
| Restored donor values; frozen student/basis | No | 0.363982514 | 0.587274956 | 0.587274956 | +0.002078139 | 8.92% | 0.575696636 |
| Restored supervision only; retrained | Yes | 0.363228976 | 0.585291720 | 0.585291720 | +0.000094902 | 0.41% | 0.575649213 |
| Restored donor values at train/inference; old targets | Yes | 0.363940361 | 0.587318743 | 0.587318743 | +0.002121926 | 9.11% | 0.575767886 |
| Restored donor values + supervision; old basis | Yes | 0.363987161 | 0.587338868 | 0.587338868 | +0.002142051 | 9.20% | 0.575766294 |
| Restored values + rebuilt SVD; frozen student | No | 0.364328166 | 0.587778635 | 0.587778635 | +0.002581818 | 11.09% | 0.575648758 |
| Restored values + rebuilt SVD + retrained student | Yes | 0.364332907 | 0.587850248 | 0.587850248 | +0.002653431 | 11.39% | 0.575728773 |

## What the tranche establishes

The main improvement is in the response values supplied by donors. At fixed student queries, teacher keys, retrieval weights and response basis, replacing donor coefficients alone raises HOLD by **0.002078139**. Changing only supervised training targets adds **0.000094902**. Relearning both with the old basis reaches **0.587338868**. The donor/target 2x2 interaction is **−0.000074777 HOLD** and **−0.000065251 TUNE**; these effects should not be added as independent gains.

Refitting the same SVD construction on restored FIT responses improves the frozen-student result from **0.587274956** to **0.587778635**, a further **0.000503679**. Relearning the student adds only **0.000071613** at the canonical seed. This is a response-value/basis gain with almost unchanged retrieval geometry. It is not a descriptor, teacher or control-state improvement.

The selected canonical waterfall is **0.585196817 + 0.002078139 donor values + 0.000503679 rebuilt response basis = 0.587778635**. It recovers **11.09% of the remaining same-population gap**, leaving **0.020707800** to the fixed historical **0.608486435** reference. This does not establish that the full reference is reachable under the strict contract.

The gain is specific to the agreed response population: at the selected configuration, original-current-truth HOLD changes only from **0.575580447** to **0.575648758**. The primary comparison is still a genuine prediction improvement at fixed evaluation truth; its magnitude depends on which treated population defines the task.

## Three-seed confirmation and selection

The additional-seed candidate set was declared before its HOLD evaluation: agreed baseline, rebuilt basis with frozen student, and rebuilt basis with retrained student. Select by mean TUNE across seeds 123460/123461/123462. The historical response arrays and SVD basis are identical across student seeds.

| Configuration | Mean TUNE | Mean HOLD | Mean paired HOLD gain |
|---|---:|---:|---:|
| Agreed baseline | 0.363092820 | 0.585019504 | +0.000000000 |
| Restored values + rebuilt SVD; frozen student | 0.364317827 | 0.587511881 | +0.002492376 |
| Restored values + rebuilt SVD + retrained student | 0.364296309 | 0.587605222 | +0.002585718 |

The retrained variant had the highest canonical TUNE and higher HOLD across the three seeds, but the frozen-student variant has the highest **mean TUNE** (by 0.000021518). The frozen-student configuration is therefore selected. This narrow comparison does not establish a broad disadvantage to retraining.

| Arm | Seed | TUNE PD | HOLD PD | Paired HOLD gain |
|---|---:|---:|---:|---:|
| CURRENT | 123460 | 0.363116925 | 0.585196817 | +0.000000000 |
| rebuilt_basis_frozen_student | 123460 | 0.364328166 | 0.587778635 | +0.002581818 |
| rebuilt_basis_retrained | 123460 | 0.364332907 | 0.587850248 | +0.002653431 |
| CURRENT | 123461 | 0.363450168 | 0.583998699 | +0.000000000 |
| rebuilt_basis_frozen_student | 123461 | 0.364646266 | 0.586408555 | +0.002409856 |
| rebuilt_basis_retrained | 123461 | 0.364605966 | 0.586565578 | +0.002566878 |
| CURRENT | 123462 | 0.362711366 | 0.585862997 | +0.000000000 |
| rebuilt_basis_frozen_student | 123462 | 0.363979050 | 0.588348452 | +0.002485456 |
| rebuilt_basis_retrained | 123462 | 0.363950055 | 0.588399841 | +0.002536844 |

## Population and numerical checks

Restored FIT contains **202537 treated cells**, versus 197151 previously: **5386 restored cells**, changing 1108 of 1427 perturbation means. TUNE contains 50963 versus 49780 treated cells. Controls are unchanged. The response basis fits only the 1427 FIT perturbation residuals. TUNE rows are only projected and evaluated. No FIT+TUNE refit occurs.

The existing SVD decoder reproduced **byte-identically** on the current residuals. Settings remain rank 210, signed-SVD threshold 0.15, decoder ridge 0.001, centered coordinate projection ridge 0.001. Linear projection of means matches the archived cell-averaged coordinates within **3.815e−6 FIT / 2.623e−6 TUNE**. Old-basis updates are anchored to exact archived coefficients so a zero population change is an exact no-op.

The unchanged training loop reproduced every original seed checkpoint with **maximum parameter error 0.0**. All original three-seed baseline predictions replayed with error 0.0. Fresh-process replay of every canonical arm and every confirmation arm was **byte-identical**, maximum error 0.0.

## Diagnostics

Every arm records FIT/TUNE coefficient row correlation, restored-target coefficient correlation, independent loss terms per epoch, teacher alignment, stable rank, pair cosine, query-only HOLD, donor entropy/effective support, concentration, and family/response logits. TUNE identity alignment is unavailable because the immutable source has FIT teacher keys only; no value is fabricated. FIT queries are supervised and self-donor-masked, not out-of-fold.

For the selected frozen student, teacher alignment and retrieval weights are exactly unchanged. Family64 stable rank remains 20.415960 and mean pair cosine 0.017576; student-query stable rank 6.941823 and mean pair cosine 0.167390. HOLD entropy-effective donor count remains 239.265915 and top-one donor mass 0.091109. Query-only HOLD decreases from 0.547245692 to 0.545623233 even as the full scorer improves, so this tranche does not remove dependence on the Family64 similarity term. Coefficient correlations across different bases are not directly comparable as geometry-free quality measures.

## Provenance and next boundary

Canonical ViperCloud revision **01d9cf70fd89de63389e33db042a6244b6c2e19e2e25fff14ebcada52a0b83c5** contains **64 verified files / 764948070 bytes**. Confirmation revision **2b7b62fae987355f55f880b314b6f05360db32656637dfa907b677c41cfdd05d** contains **38 verified files / 493128870 bytes**.

- [Canonical measurements and diagnostics](../../../archive/reports/direct_mil_gap/response_population/response-population-36291627460-1/results.json)
- [Three-seed measurements](../../../archive/reports/direct_mil_gap/response_population/response-population-seeds-36291936229-1/results.json)
- [Mean-TUNE selection freeze](../../../archive/reports/direct_mil_gap/response_population/response-population-seeds-36291936229-1/tune_freeze.json)
- [Response construction and hash](../../../archive/reports/direct_mil_gap/response_population/response-population-36291627460-1/response_build.json)
- [Selected candidate](../../../archive/configs/frozen_direct_mil_response_population_candidate_2026-09-26.json)

This tranche is complete. The next separate intervention is regeneration of the **current Family64 recipe from the restored FIT response coefficients**, with existing control predictions and ctrl19 still frozen. No descriptor regeneration was included here.
