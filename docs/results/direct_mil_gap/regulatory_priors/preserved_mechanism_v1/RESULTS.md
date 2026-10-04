# Preserve the learned mechanism while restoring the successful backbone

**Scope:** this is a temporary diagnostic warm start. It has zero training updates and does not satisfy [fresh unified training from inputs](../UNIFIED_TRAINING_ACCEPTANCE.md). The final model must relearn its predictor parameters jointly from the declared inputs while retaining the validated architecture, priors and calibration rules.

The positive real-versus-shuffled result is retained. Across the three recent matched four-update comparisons, real targets exceed shuffled targets on both TUNE and HOLD. These are small development signals, while each real arm remains slightly below its activity-disabled control on HOLD. The whole-model recovery failure does not justify discarding the learned mechanism.

| Matched training comparison | Real minus shuffled TUNE | Real minus shuffled HOLD |
|---|---:|---:|
| Signed calibration, inherited Adam | +0.000051653 | +0.000012995 |
| Same objective, fresh Adam | +0.000052036 | +0.000012652 |
| Clean deployed-expression finishing | +0.000040787 | +0.000032665 |

Sources: [signed calibration](../signed_activity_v1/RESULTS.md), [optimizer and finishing comparisons](../baseline_recovery_v1/RESULTS.md). These trials share data and ancestry and are not independent statistical replications.

## Preservation contract

The warm start restores the verified heterogeneous checkpoint's shared weights. It retains the complete learned `MechanismActivity`, signed channel gains and directions, common expression decoder, fixed calibration and FIT-derived amplitude caps from the reviewed signed-calibration checkpoint. No mechanism recalibration or response refitting occurs. Its learned optimizer moments are transferred as well.

The older gene/region response-message module is separate from this directed process/activity module. One initialization control returns only that older AG module's additional parameters to their original seeded values. It retains the same AG nodes, edges, full element/context and measured assay inputs, canonical IDs and evidence-gate architecture. The successful backbone's original eight relation-gate rows are retained. Neither model is frozen, and the optimizer covers all trainable parameters exactly once. Expanded twelve-row gates start fresh Adam moments because their shape differs from the original eight-row gates; all compatible backbone state and learned activity/decoder state is retained.

The assay assets and directed process graph remain pinned. The restored model must preserve the mechanism parameter/calibration hash and every graph buffer bitwise. The shared decoder must reproduce its prediction bitwise when supplied identical coefficient and activity tensors. Recomputing activity uses CUDA atomic scatter sums, so that separate check uses numerical tolerance and measures repeatability on the untouched source as well. Its prediction effect is then measured again using the restored backbone. This catches a transfer that keeps the weights but makes the branch functionally silent.

The check is checkpoint-only. Target shuffling here is a fixed-checkpoint intervention using the same learned weights, distinct from the earlier matched independently trained shuffled arm. It is not a new matched training result.

## Verified warm-start result

The successful check completed in **31.75 seconds** on Actions/L4. [Run](https://github.com/pvd232/rico-rebuild/actions/runs/36757657605) · [checkpoint and artifact receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/preserved_mechanism_v1/github_receipt.json) · [complete checks and scores](../../../../../archive/reports/direct_mil_gap/regulatory_priors/preserved_mechanism_v1/warmstart.json).

All learned mechanism parameters, calibration and graph buffers are bitwise equal after transfer. The shared decoder is bitwise identical on fixed inputs. Recomputed activity differs by at most 1.91e-6, exactly the maximum observed when repeating the untouched source; decoded prediction differs by at most 2.98e-8. The FIT mechanism-effect RMS ratio is **0.999999834**, retaining effectively 100% of the source effect. Its influence remains **0.5181% of FIT reference response RMS**.

| Fixed model/intervention | TUNE | HOLD |
|---|---:|---:|
| Reviewed learned source | 0.661897532 | 0.618464883 |
| Successful backbone + trained old AG + retained mechanism | 0.662441731 | 0.618565820 |
| Successful backbone + fresh old AG + retained mechanism | 0.662405587 | 0.618767230 |
| Same warm start, activity disabled | 0.662397852 | 0.618775467 |
| Same warm start, activity targets shuffled | 0.662382848 | 0.618757581 |
| Successful backbone + retained mechanism, old AG relations disabled | 0.662515173 | 0.618844585 |
| Historical baseline replay | 0.662507765 | 0.618852720 |

The complete warm start reaches **0.662405587 TUNE / 0.618767230 HOLD**, recovering 0.000302348 HOLD from the reviewed source while retaining the learned mechanism. It remains **0.000085490 below** the historical HOLD reference. No training update was taken, so this is an improved starting checkpoint, not a trained recovery result.

In this fixed warm start, real targets beat shuffled targets by **0.000022739 TUNE / 0.000009649 HOLD**. Compared with activity disabled, real targets add 0.000007735 TUNE and lose 0.000008237 HOLD. The positive assignment signal is still present; a net HOLD benefit over disabling activity remains unproven.

Disabling only the old AG message relations while retaining the learned activity gives HOLD **0.618844585**, within 0.000008135 of the historical reference. That diagnostic localizes most remaining loss to the older response-message route; it does not remove AG-derived activity channels. The saved warm-start checkpoint nevertheless retains all old AG relations and assay inputs. The next correction should address that older route's integration while keeping this learned mechanism intact. Joint training and matched independently trained controls still need to follow a successful integration check.

The saved checkpoint includes the model, optimizer, source hashes and warm-start receipt and has passed strict reload/score replay. Model binaries remain in the 30-day Actions artifact. Two earlier attempts stopped before saving a warm start: one exposed unsupported sparse-CSR deepcopy, and one exposed an overly strict bitwise recomputation check for atomic CUDA sums. Both are recorded in the receipt; neither changed or retrained the learned mechanism.
