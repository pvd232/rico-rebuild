# Completed calibration and historical teacher restoration tranche

The seven-arm cross-fitted calibration panel, the first eight teacher mechanism probes, and the remaining historical teacher recipe tests are complete. The latter comprise six single factors, three declared coupled tests, and one final constructor/RNG diagnostic. Only the restoration screen’s TUNE winner received two extra student-seed confirmations.

The surviving follow-up is **raw210 cell coordinates plus historical sampled-FIT normalization**, retaining the current teacher objective and10-epoch budget. It reaches **mean TUNE 0.366822699 (+0.000139853)** and **mean HOLD 0.589480016 (+0.000507551)** versus the previously promoted response210 model. Canonical HOLD is **0.589169143**, slightly below the prior **0.589303211**. Both checkpoints remain pinned: [raw210 follow-up](../../../archive/configs/frozen_direct_mil_teacher_raw210_candidate_2026-09-27.json) and [previous response210](../../../archive/configs/frozen_direct_mil_teacher_response210_candidate_2026-09-27.json).

This is one student at inference. The three-seed mean summarizes separate confirmation runs; predictions are not ensembled. All numerical execution used GitHub Actions on mantra-rico-l4. Controls, ctrl19/control20, the cluster predictor and gene-shift path stayed frozen.

## Calibration outcome

All seven declared cross-fitted calibration variants were evaluated, and the TUNE-selected lower-shrink arm was confirmed on two extra student seeds. Mean TUNE increased by0.000587178; mean HOLD changed from0.587319453 to0.587171514, a loss of0.000147938. This panel used the frozen model before the response210 teacher intervention. It does not estimate calibration on the new raw210 teacher. The complete table and FIT cross-fitting details are in [CROSSFIT_RESULTS.md](CROSSFIT_RESULTS.md). No calibration is added to the pinned teacher candidates.

## Every remaining teacher-contract arm

Scores use the adopted historical-treated/current-controls truth. Every arm retrains the student at16 epochs with its descriptor, objective, donors, scorer, response basis, decoder and control path fixed. Teachers are retrained for canonical arms; the two confirmation students reuse the exact selected teacher. Step02 and Step03 HOLD coincide because there is no added readout calibration. Deltas compare the same student seed against the promoted response210 root.

| Arm | Changed from response210 root | Retrained? | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Paired delta HOLD | Incremental recovered gap |
|---|---|---|---:|---:|---:|---:|---:|
| Frozen canonical response210 | None | No | 0.367111318 | 0.589303211 | 0.589303211 | +0.000000000 | 0.000% |
| control_tail64_s123460 | Append FIT matched-control coefficient SVD64 to teacher query | Teacher + student | 0.367269343 | 0.589676067 | 0.589676067 | +0.000372856 | 1.944% |
| response40_s123460 | Append rebuilt structured FIT response40 to query | Teacher + student | 0.366866827 | 0.587779980 | 0.587779980 | -0.001523231 | -7.940% |
| cell_control20_s123460 | Append frozen cell-control20 to response210 bags | Teacher + student | 0.367141250 | 0.589404945 | 0.589404945 | +0.000101735 | 0.530% |
| raw_coefficient_bag_s123460 | Raw210 frame + historical sampled-FIT normalization | Teacher + student | 0.367592852 | 0.589169143 | 0.589169143 | -0.000134068 | -0.699% |
| historical_objective10_s123460 | Historical raw coefficient MSE + gene MSE; epoch10 | Teacher + student | 0.352042975 | 0.569814206 | 0.569814206 | -0.019489005 | -101.594% |
| current_objective48_s123460 | Current teacher loss; epoch48 | Teacher + student | 0.365461684 | 0.585133065 | 0.585133065 | -0.004170146 | -21.739% |
| historical_objective48_s123460 | Historical teacher loss and epoch48 | Teacher + student | 0.349373312 | 0.564530736 | 0.564530736 | -0.024772475 | -129.136% |
| full_inputs_current10_s123460 | Raw230 bag + core84/response40 query; current loss/epoch10 | Teacher + student | 0.366323826 | 0.584935131 | 0.584935131 | -0.004368080 | -22.770% |
| full_contract48_s123460 | Full reconstructed inputs + historical loss/epoch48; matched current initialization | Teacher + student | 0.348697803 | 0.565299541 | 0.565299541 | -0.024003670 | -125.128% |
| full_contract_clean_historical_rng_s123460 | Full reconstructed recipe + clean historical constructor/batch order | Teacher + student | 0.349217250 | 0.564190600 | 0.564190600 | -0.025112610 | -130.909% |
| raw_coefficient_bag_s123461 | Raw210 frame + historical sampled-FIT normalization | Student only | 0.367062133 | 0.590424789 | 0.590424789 | +0.000758889 | 4.032% |
| raw_coefficient_bag_s123462 | Raw210 frame + historical sampled-FIT normalization | Student only | 0.365813111 | 0.588846117 | 0.588846117 | +0.000897831 | 4.372% |

The recovery column measures the remaining same-population, same-seed gap to0.608486435. It is not the original0.574751 nominal recovery formula.

## Seed confirmation

| Seed | Reference TUNE | Raw210 TUNE | Reference HOLD | Raw210 HOLD | Delta HOLD |
|---:|---:|---:|---:|---:|---:|
| 123460 | 0.367111318 | 0.367592852 | 0.589303211 | 0.589169143 | -0.000134068 |
| 123461 | 0.366489565 | 0.367062133 | 0.589665900 | 0.590424789 | +0.000758889 |
| 123462 | 0.366447653 | 0.365813111 | 0.587948285 | 0.588846117 | +0.000897831 |
| Mean | 0.366682845 | 0.366822699 | 0.588972465 | 0.589480016 | +0.000507551 |

The canonical TUNE winner was chosen before the extra-seed runs. Final selection compares paired three-seed mean TUNE. Individual student seeds were not selected by HOLD. Raw210 is a small mean gain, not a canonical HOLD gain and not evidence of a precise population-level improvement. The changed coordinate frame and normalization are bundled in this input-contract intervention; their individual contributions remain unseparated.

## Coupled effects and stopping decisions

TUNE: objective×duration interaction **-0.001020030**; full-input×historical-training-recipe interaction **+0.000111983**. These are measured difference-in-differences, not sums of standalone gains.
HOLD: objective×duration interaction **-0.001113325**; full-input×historical-training-recipe interaction **+0.005136885**. These are measured difference-in-differences, not sums of standalone gains.

Historical response40 loses TUNE. The old loss, longer training, their combination, and the full reconstructed recipe also lose TUNE. The final clean historical constructor diagnostic reaches TUNE **0.349217250**, HOLD **0.564190600**; it does not rescue the recipe. Those branches are closed without further sweeps.

The control-response SVD tail and appended cell-control20 have small positive canonical signals, but neither wins TUNE. They have not received seed confirmation. No claim of a reliable gain is made for them, and the full-input joint arm does not isolate every possible pair of positive components.

The results are conditional on the current student learning, coefficient memory, scorer and controls. A negative restored-teacher intervention does not invalidate the archived historical system or prove that all teacher/memory/student interactions have been exhausted.

## What the teacher loss diagnostics show

At the last training epoch, the promoted response210 teacher has gene MSE0.001778753 and retrieval correlation loss0.250716484. The full reconstructed historical recipe lowers gene MSE to0.001163899 but raises retrieval correlation loss to0.433274594. The historical loss improves its coefficient/gene head while its identity vectors are less useful for donor retrieval under the current stack. These are weighted last-epoch FIT training averages with lagged donor keys, not independent validation or final frozen-key retrieval metrics. Raw versus standardized coefficient MSE must not be compared as if they shared a scale. See [teacher training terms](../../../archive/reports/direct_mil_gap/teacher_contract_training_terms.json); full histories are in Viper.

## Contract fidelity and legality

The archived selected YAML specifies additive four-head attention, cell-response coefficients plus cell controls, core83+response40 conditioning, raw coefficient MSE plus gene MSE, and teacher48. The source hashes and selected YAML are preserved in this repository. The block called soft semantic16 was actually one-hot in the archived selected artifact. The rebuild preserves its raw-hard16 / rotated-semantic16 / rotated-spectral8 application rather than substituting a40-D PCA.

The strict counterpart uses current control20 rather than historical control19, so its complete query has124 columns. Control-coefficient SVD, varimax and response-block graphs fit only FIT. Existing predicted controls remain unchanged; matched-control coefficient SVD is privileged FIT teacher context only. TUNE/HOLD do not receive response-cell teacher embeddings. The student, donor responses, decoder and gene shift retain their pinned current contracts.

Reconstructing raw cell coordinates used every coordinate of the complete210-D orthogonal basis. The measured orthogonality error is7.002805824107838e-08; complete round-trip maximum error is2.002716064453125e-05 and relative error4.7531955260637915e-07. These are recorded floating-point errors in an invertible frame change, not a lossy inverse of64-D data. Cell IDs/masks match the pinned bags.

The nine controlled arms share the current deterministic initial state and batch RNG. The final additional diagnostic uses the historical cell-first constructor and recorded batch seed with deterministic seeding; it does not reintroduce the student constructor bug. Historical FIT+TUNE feature fitting and privileged-TUNE teacher checkpoint selection are replaced by FIT-only feature fitting and fixed endpoints scored through the deployable student. This completes the tested strict analogue of the teacher recipe, not a byte-identical replay of historical upstream inputs that fall outside the current fitting contract.

For every fitted arm: FIT fitting=yes; TUNE fitting=no; FIT+TUNE refit=no; HOLD fitting=no; new-arm HOLD predictions are hashed before truth is opened. All teachers and students passed fresh-process replay at maximum absolute error0.0. Extending the current teacher to48 also reproduced the pinned epoch10 parameters exactly before continuing.

## Diagnostics for every completed arm

| Arm | FIT coefficient r | TUNE coefficient r | FIT teacher cosine | FIT query stable rank | FIT pair cosine | Query-only HOLD |
|---|---:|---:|---:|---:|---:|---:|
| control_tail64_s123460 | 0.705989 | 0.619125 | 0.817160 | 6.776714 | 0.062655 | 0.547811642 |
| response40_s123460 | 0.716312 | 0.617401 | 0.825068 | 6.727051 | 0.060333 | 0.549055726 |
| cell_control20_s123460 | 0.707180 | 0.618489 | 0.818355 | 6.993725 | 0.054880 | 0.548381219 |
| raw_coefficient_bag_s123460 | 0.707140 | 0.619598 | 0.823121 | 6.616560 | 0.061961 | 0.546841653 |
| historical_objective10_s123460 | 0.638085 | 0.605158 | 0.959760 | 4.107271 | 0.762737 | 0.462712680 |
| current_objective48_s123460 | 0.716331 | 0.616066 | 0.842741 | 6.982413 | 0.090029 | 0.539121385 |
| historical_objective48_s123460 | 0.632227 | 0.601482 | 0.950302 | 4.161522 | 0.785403 | 0.448141533 |
| full_inputs_current10_s123460 | 0.718010 | 0.616910 | 0.810110 | 6.651666 | 0.060044 | 0.543485105 |
| full_contract48_s123460 | 0.631339 | 0.600577 | 0.944999 | 3.891140 | 0.784436 | 0.447662407 |
| full_contract_clean_historical_rng_s123460 | 0.632626 | 0.601674 | 0.945008 | 3.733769 | 0.777920 | 0.448135373 |
| raw_coefficient_bag_s123461 | 0.706891 | 0.619303 | 0.822089 | 6.533881 | 0.061352 | 0.547589250 |
| raw_coefficient_bag_s123462 | 0.706815 | 0.617253 | 0.823369 | 6.600076 | 0.063317 | 0.547043904 |

| Arm | HOLD effective donors | Entropy | Top1 mass | Top10 mass | Family logit mean / SD | Response logit mean / SD |
|---|---:|---:|---:|---:|---|---|
| control_tail64_s123460 | 235.086 | 4.818724 | 0.095522 | 0.421094 | 0.014954 / 0.677611 | 0.172752 / 0.975514 |
| response40_s123460 | 229.682 | 4.802376 | 0.094406 | 0.420128 | 0.014954 / 0.677611 | 0.149896 / 1.024113 |
| cell_control20_s123460 | 231.290 | 4.800269 | 0.095343 | 0.423491 | 0.014954 / 0.677611 | 0.145493 / 0.968941 |
| raw_coefficient_bag_s123460 | 233.217 | 4.794527 | 0.094852 | 0.422426 | 0.014954 / 0.677611 | 0.157487 / 0.992230 |
| historical_objective10_s123460 | 564.419 | 6.105674 | 0.035239 | 0.193589 | 0.014954 / 0.677611 | 3.549800 / 1.235581 |
| current_objective48_s123460 | 235.603 | 4.849355 | 0.090131 | 0.408737 | 0.014954 / 0.677611 | 0.287937 / 1.144555 |
| historical_objective48_s123460 | 606.032 | 6.223320 | 0.032125 | 0.175490 | 0.014954 / 0.677611 | 3.715715 / 1.284490 |
| full_inputs_current10_s123460 | 244.735 | 4.872779 | 0.091454 | 0.408295 | 0.014954 / 0.677611 | 0.175147 / 1.004726 |
| full_contract48_s123460 | 606.659 | 6.214614 | 0.032861 | 0.177651 | 0.014954 / 0.677611 | 3.677162 / 1.395214 |
| full_contract_clean_historical_rng_s123460 | 607.362 | 6.211690 | 0.033201 | 0.177181 | 0.014954 / 0.677611 | 3.660641 / 1.402179 |
| raw_coefficient_bag_s123461 | 229.731 | 4.786095 | 0.094603 | 0.423859 | 0.014954 / 0.677611 | 0.134740 / 0.996081 |
| raw_coefficient_bag_s123462 | 235.648 | 4.800483 | 0.094175 | 0.421170 | 0.014954 / 0.677611 | 0.156911 / 0.990056 |

FIT and TUNE per-term student loss histories, additional donor diagnostics and all artifact hashes are in the JSON records. TUNE student-to-teacher cosine is unavailable because no privileged TUNE teacher embeddings were constructed.

## Original-truth accounting, separately

| Canonical arm | Original-truth HOLD | Delta vs0.574751 | Nominal recovered fraction |
|---|---:|---:|---:|
| control_tail64_s123460 | 0.577340632 | +0.002589632 | 9.316% |
| response40_s123460 | 0.575486002 | +0.000735002 | 2.644% |
| cell_control20_s123460 | 0.577076076 | +0.002325076 | 8.364% |
| raw_coefficient_bag_s123460 | 0.576820134 | +0.002069134 | 7.443% |
| historical_objective10_s123460 | 0.555117523 | -0.019633477 | -70.627% |
| current_objective48_s123460 | 0.572727535 | -0.002023465 | -7.279% |
| historical_objective48_s123460 | 0.549428453 | -0.025322547 | -91.092% |
| full_inputs_current10_s123460 | 0.572591864 | -0.002159136 | -7.767% |
| full_contract48_s123460 | 0.550275628 | -0.024475372 | -88.044% |
| full_contract_clean_historical_rng_s123460 | 0.549048856 | -0.025702144 | -92.457% |

## Provenance

| Actions run | Source commit | Viper revision | Verified files | Records |
|---|---|---|---:|---|
| [36340633240](https://github.com/pvd232/rico-rebuild/actions/runs/36340633240) | `2125b0d0b309414152222d2be7d59dd5313dd855` | `1ba2d4546c191dee1e548418318eaad2c1e61a274810da9750bd33e996e97222` | 80 | [JSON](../../../archive/reports/direct_mil_gap/crossfit/36340633240/results.json) |
| [36340762261](https://github.com/pvd232/rico-rebuild/actions/runs/36340762261) | `971e9bff82590765d95cf3ebd202c02409911651` | `74fc360e118aab96690e54dc8c2409ea77345278208ac6c695a700bbe14d3027` | 39 | [JSON](../../../archive/reports/direct_mil_gap/crossfit/36340762261/results.json) |
| [36341482630](https://github.com/pvd232/rico-rebuild/actions/runs/36341482630) | `6b49e6ef4321050150d9524495fa742180fabb85` | `68843cec2295504de79729a589349cc6b76b30b925e63c0ca37fb1edd6d828df` | 18 | [JSON](../../../archive/reports/direct_mil_gap/crossfit/36341482630/results.json) |
| [36341109405](https://github.com/pvd232/rico-rebuild/actions/runs/36341109405) | `4ca471ac2b7afeef13f643de7852972a0e36d56a` | `3cd1e7491760beeaa85572e4a232d407b5f907a9a9b99417c35bafd8b651ca43` | 17 | [JSON](../../../archive/reports/direct_mil_gap/crossfit/36341109405/results.json) |

Each record includes the teacher and student checkpoint/key hashes, bag/query input hashes, HOLD prediction hash, exact component changes, fixed epoch settings and split-fitting flags. The initial response210 candidate and all prior selection records remain unchanged.
