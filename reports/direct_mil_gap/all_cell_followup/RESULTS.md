# All-cell normalization and added-cell attention

**Decision: retain the verified 192-cell baseline.** Normalizing the all-cell teacher on all valid FIT cells did not recover parity. The baseline remains mean HOLD **0.589048610**, leaving **0.000943412** to the pre-alignment reference 0.589992022.

HOLD is explicitly used for development selection and is not an independent test. Parameters were fitted on FIT only, with TUNE as a broad consistency check and no FIT+TUNE refit. Teacher seed 123460 is fixed; the three-seed check varies student seeds only.

## Matched score comparison

The saved all-cell teacher keeps the normalization fitted on the valid 192-cell bags. The new teacher changes only its cell-input normalization to use all 202537 valid FIT cells. Cell IDs, order and masks; shared 176-D identity; 64-D cell projection; 210-D targets and their separate standardization; decoder; losses; optimizer; initialization tensors; epoch counts; and scoring are unchanged. Controls, anchors and ridge encoder are also unchanged.

| Recipe | Mean TUNE PD | Mean HOLD PD | Change vs baseline |
|---|---:|---:|---:|
| Retained baseline, cap 192 | 0.365608402 | 0.589048610 | +0.000000000 |
| All cells, original normalization | 0.365633465 | 0.588957025 | -0.000091585 |
| All cells, all-FIT normalization | 0.365603547 | 0.588972186 | -0.000076424 |

The paired normalization change is **+0.000015162 HOLD** and **-0.000029918 TUNE**. All rows above average the same three student seeds.

| Student seed | Original all-cell HOLD | Normalized all-cell TUNE | Normalized all-cell HOLD | HOLD change vs original all-cell | HOLD change vs baseline |
|---|---:|---:|---:|---:|---:|
| 123460 | 0.589536378 | 0.366322079 | 0.589537167 | +0.000000789 | -0.000052451 |
| 123461 | 0.590945716 | 0.367273778 | 0.590952541 | +0.000006825 | -0.000018479 |
| 123462 | 0.586388980 | 0.363214784 | 0.586426850 | +0.000037871 | -0.000158341 |

The initial canonical screen completed both arms below. Because the tiny difference did not resolve the observed student-seed sensitivity, the follow-up reused the trained normalized teacher for all three student seeds. Canonical model and HOLD prediction hashes repeat exactly.

| Canonical arm, student seed 123460 | TUNE PD | HOLD PD |
|---|---:|---:|
| all_cells | 0.366319627 | 0.589536378 |
| all_cells_fit_normalized | 0.366322079 | 0.589537167 |

## Do added cells reach the teacher?

Yes: pooling attention on the added cells is approximately proportional to their count. Added means absent from that perturbation's original deterministic 192-cell bag; it does not mean newly restored versus previously retained population. The following are unweighted averages over the 288 FIT perturbations containing more than 192 cells.

| Teacher | Added count fraction | Added pooling attention | Attention/count ratio | Effective cells (Simpson) | Top-1 attention |
|---|---:|---:|---:|---:|---:|
| cap384 | 27.545% | 27.544% | 0.998789 | 258.652 | 0.752% |
| all_cells | 27.553% | 27.552% | 0.999067 | 280.700 | 0.729% |
| all_cells_fit_normalized | 27.553% | 27.554% | 0.999088 | 280.731 | 0.728% |

The all-cell bags add 30305 cells to the original 172232 sampled cells, reaching all 202537. The 384-cell bags contain 195866 cells: they add 25460 original-unsampled cells but omit 1826 original-sampled cells because the deterministic samples are not nested. Thus 384 was a sample-size change with some replacement, not simply an append operation. All-cell bags omit no original-sampled cells.

Pooling weights alone are not causal attribution: self-attention already mixes cell information. We therefore passed the exact original 192 IDs through each trained teacher using that teacher's own normalization, recomputing self-attention and pooling.

| Teacher | Mean key cosine vs original 192 | 10th percentile | Minimum | Perturbations below 0.95 | Mean coefficient-head change (standardized RMSE) |
|---|---:|---:|---:|---:|---:|
| cap384 | 0.990278 | 0.977390 | 0.901236 | 9 / 288 | 0.060219 |
| all_cells | 0.990808 | 0.978469 | 0.915114 | 8 / 288 | 0.059339 |
| all_cells_fit_normalized | 0.990771 | 0.978485 | 0.915822 | 8 / 288 | 0.059784 |

For both all-cell teachers this counterfactual removes only added cells. For the 384 teacher it also restores original cells that its sample omitted, so it is not pure removal. Unaffected perturbations agree within floating point kernel roundoff; the full hooked teacher keys replay exactly.

These results show broad use of added cells and modest average key sensitivity, with a small more-sensitive tail. They do not identify biological versus technical contributions, and do not rule out a different architecture or objective making better use of the larger population. They do argue against ignored added cells or the inherited normalizer being the explanation for this all-cell result.

The saved training curves closely track the 192-cell baseline through epoch 25. Final training coefficient MSE is 0.562503 for baseline, 0.561174 for original all-cell and 0.561584 for normalized all-cell; retrieval MSE is 0.927865, 0.927324 and 0.927693, respectively. These are training diagnostics under the fixed schedule, not convergence guarantees. No additional schedule sweep was run.

## Normalization and verification

- Original all-cell inputs had maximum absolute feature mean 0.061173; their mean feature standard deviation was 1.010595, with maximum 1.056043. The scale mismatch was modest.
- New moments were fitted in float64 on each of the 202537 valid FIT cells exactly once, excluding padding. Bags are float32, with padding zero. Agreement with direct raw64 all-FIT normalization is within 9.53674316e-07.
- New valid-cell maximum absolute mean is 1.56281238e-10; maximum standard-deviation error from one is 3.507582e-10.
- Both 64-D teachers start with identical seeded parameter tensors. The first layer is not reparameterized to cancel the input scaling; all training parameters and update counts are matched.
- All three pinned baseline student predictions replay exactly. Saved all-cell canonical checkpoint/prediction hashes match the earlier cap confirmation. Every new teacher key and student prediction replays exactly in a fresh process, with maximum error zero. Every published cloud file is verified.

## Provenance

| Run | Purpose | Source commit | Replayed student arms | Viper revision |
|---|---|---|---:|---|
| [36536709915](https://github.com/pvd232/rico-rebuild/actions/runs/36536709915) | Attention and canonical normalization A/B | `2a855fdbb388fc55478788bcfc6d11dad0159af1` | 2 | `fd83efde7895d813cfdd8125065ac2d1294170cfd0857ce4160f32f59e074fa3` |
| [36537152156](https://github.com/pvd232/rico-rebuild/actions/runs/36537152156) | Three-student-seed normalization check | `198838667d7f90b27bb5221fb467454f88a9cea2` | 3 | `40cbf36732259678f5350afd215caf4c71bbad5b768e98c451f5af6c85987fcf` |

Source cap run: [36531836692](https://github.com/pvd232/rico-rebuild/actions/runs/36531836692), Viper revision `fa3c5242a8a81c725f98359c5fb566f1659a4ee030ee2ba4e1a596ce96f4c76f`. Full previous results: [teacher probes](../teacher_probes/RESULTS.md).

Raw scores, per-perturbation attention/removal diagnostics, normalization moments checks, loss histories, gradient diagnostics, file hashes and Viper references are under `runs/<run>/`. Numerical models and predictions are in each published snapshot under `experiments/direct_mil_press_graph/<run>/variants/` and `arms/`; input bags are under `inputs/`. Viper coordinates are included in each `cloud_results.ref.json`.

Retained receipt: [frozen_direct_mil_aligned_retuned_candidate_2026-09-29.json](../../../configs/frozen_direct_mil_aligned_retuned_candidate_2026-09-29.json). No replacement is frozen and no further Step03 calibration is performed.
