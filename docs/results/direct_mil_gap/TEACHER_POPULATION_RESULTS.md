# Matched teacher cell-population results

Adding the restored cells reduces mean HOLD by 0.000475968 in this matched comparison. This measures a harmful population effect conditional on the rebuilt representation and training recipe; it does not attribute every original-versus-rebuilt difference to cells.

The canonical population effect is **-0.000666248 HOLD PD**; the mean effect over three student seeds is **-0.000475968 HOLD PD** and **-0.000306603 TUNE PD**. These are restored cells minus old cells. Mean TUNE selects **old_cells**; no production default is changed.

The population increment accounts for **23.2%** of the matched epoch-25 mean teacher drop from the archived original teacher (0.588573651) to the rebuilt restored-cell teacher (0.586524609). The other measured increment is **-0.001573074**, approximately **76.8%** of that drop. This is a conditional decomposition, not proof that the added cells are intrinsically poor quality. Restored cells reduce HOLD in **2/3** paired student seeds; one seed changes in the opposite direction.

## Controlled comparison

The only upstream intervention is the teacher FIT-cell pool: 197,151 old cells versus 202,537 restored cells. Response210 decoder, donor values and training targets, teacher response64 projection and normalization, Family64, PPI112, teacher seed 123460 and epoch 25, student epoch 16, scorer and control branch all remain fixed. Population-dependent OT and deterministic bag membership are recomputed by the same recipe.

The old-cell teacher still predicts the same restored-population targets. Its input cell mean is not moved to the restored treated mean. This is a conditional teacher-input ablation, not a fully old-population model. Three student seeds share one teacher per population, so this does not establish teacher-seed robustness.

| Teacher input | Canonical TUNE PD | Canonical HOLD PD | Mean TUNE PD | Mean HOLD PD |
|---|---:|---:|---:|---:|
| Old FIT cells | 0.365570889 | 0.587367367 | 0.364629383 | 0.587000577 |
| Restored FIT cells | 0.364933919 | 0.586701119 | 0.364322780 | 0.586524609 |

## Where the remaining teacher difference sits

| Matched epoch-25 path | Mean HOLD PD | Conditional increment |
|---|---:|---:|
| Archived original teacher with rebuilt student inputs | 0.588573651 | Reference |
| Rebuilt teacher, old FIT cells | 0.587000577 | -0.001573074 |
| Rebuilt teacher, restored FIT cells | 0.586524609 | -0.000475968 |

The first increment contains the other teacher reconstruction differences together, including its identity inputs, response projection and targets. It is not a single-factor attribution. The second increment isolates cell population conditional on those rebuilt components. Interactions with the old representation remain unmeasured. The 0.588776315 canonical archived-teacher reference therefore must not be treated as the matched old-cell control.

## Every completed arm

Primary HOLD uses the adopted historical-treated/current-controls truth. Step02 and Step03 are equal because no extra calibration is applied. Original-truth recovered fractions use the original 0.574751385139 baseline and 0.602549948887 historical target.

| Arm | Retrained student? | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Delta vs paired restored | Original-truth HOLD | Original gap recovered |
|---|---|---:|---:|---:|---:|---:|---:|
| old_cells_s123460 | Yes | 0.365570889 | 0.587367367 | 0.587367367 | +0.000666248 | 0.575269964 | 1.87% |
| old_cells_s123461 | Yes | 0.365659250 | 0.587514434 | 0.587514434 | +0.000903666 | 0.575329684 | 2.08% |
| old_cells_s123462 | Yes | 0.362658011 | 0.586119930 | 0.586119930 | -0.000142010 | 0.574042484 | -2.55% |
| restored_cells_s123460 | Yes (checkpoint reused) | 0.364933919 | 0.586701119 | 0.586701119 | +0.000000000 | 0.574583037 | -0.61% |
| restored_cells_s123461 | Yes (checkpoint reused) | 0.365669797 | 0.586610768 | 0.586610768 | +0.000000000 | 0.574480037 | -0.98% |
| restored_cells_s123462 | Yes (checkpoint reused) | 0.362364624 | 0.586261940 | 0.586261940 | +0.000000000 | 0.574227628 | -1.88% |

## Canonical diagnostics

| Teacher input | FIT coeff corr | TUNE coeff corr | FIT teacher cosine | Student stable rank | Student pair cosine | Query-only HOLD | Effective donors | Top1 mass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| old_cells | 0.702986 | 0.616787 | 0.837813 | 7.269923 | 0.157182 | 0.545461 | 233.278 | 0.092035 |
| restored_cells | 0.703866 | 0.615737 | 0.838918 | 7.314323 | 0.157726 | 0.544442 | 233.751 | 0.091703 |

Per-epoch student FIT/TUNE coefficient MSE and correlation loss, FIT identity loss, donor entropy/concentration and family/response logit contributions are in results.json. Privileged TUNE teacher alignment/identity loss are unavailable by design. Teacher metadata records original-loop history and separate final loss terms.

## Input checks and provenance

- Perturbations with unchanged cell population: 319; maximum saved-versus-rebuilt bag error: 9.05990601e-06.
- Old-population projected residual mean error: 3.04728746e-06; control OT mean error: 5.7220459e-06.
- Saved bag cells: 169637 old and 172232 restored; both use the same cap of 192 cells per perturbation.
- The build JSON field same_selected_cell_fraction measures position-wise bag ID equality; it is not set overlap.
- All restored-reference FIT/TUNE/HOLD prediction fields are byte-identical to the preceding experiment.
- Fresh-process replay of all six students and both teacher key sets: maximum error 0.0.
- FIT-only fitting; TUNE-only selection; no FIT+TUNE refit; HOLD truth opened only after every new prediction and TUNE ranking was frozen. No deployed control-state or gene-shift refit.
- [Actions 36303089979](https://github.com/pvd232/rico-rebuild/actions/runs/36303089979), source commit `7e038fde786f6abae78978e072a3e05f3fa2700e`; all model execution on the self-hosted L4.
- ViperCloud revision `3e32ffc798173b458581a7c53cbb7c8a37d78ebcc3c4bf46dedb0057935d2bc0`; all 58 files verified, 505384395 bytes.
- [Complete JSON results and input manifests](../../../reports/direct_mil_gap/teacher_population/teacher-population-36303089979-1).
- [Predeclared protocol](TEACHER_POPULATION_PROTOCOL.md).
- Initial run 36302620833 stopped before teacher training because the harness unpacked its context tuple incorrectly. The corrected run fixes the indexing and uses four FIT-only readers to reduce atlas I/O time; the experimental comparison is unchanged.
