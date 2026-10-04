# Rebuilt-teacher regression: resolved experimental accounting

The regression is real, but it is not explained by a broken teacher implementation or by the added cells alone. The original modern teacher reconstructs with **0.0 parameter error and 0.0 key error**. The full three-factor experiment identifies a large interaction between the teacher family input and response projection. Initialization changes its size, but the fully rebuilt teacher loses HOLD for each of three paired teacher seeds. Orthogonal coordinate alignment does not restore a TUNE improvement.

All scores here use the adopted **historical treated / current control evaluation population**. “Original teacher” means the modern frozen baseline teacher, not the July historical teacher behind 0.60255. Students use the rebuilt response basis, FIT donor values, FIT targets and current rebuilt Family64; the cluster predictor, ctrl19 and retuned gene-shift regression remain frozen.

## Exact waterfall for the observed regression

These are means over the same three student seeds. Teacher seed123460 is fixed. The targets → projection → identity order was committed using the single-factor **TUNE** effects before evaluating the three new cumulative combinations. This ordering is an attribution convention; the conditional increments are measured, not assumed additive standalone effects.

| Intervention | Mean HOLD PD | Conditional change | Share of observed regression |
|---|---:|---:|---:|
| Fully rebuilt teacher, restored cells, epoch40 | 0.585916670 | — | — |
| Match original teacher duration: epoch25 | 0.586524609 | +0.000607938 | 22.9% |
| Use original FIT cell population, otherwise rebuilt | 0.587000577 | +0.000475968 | 17.9% |
| Use exact archived residual bytes on those same cells | 0.587000605 | +0.000000028 | 0.0% |
| Restore original reconstruction targets/decoder | 0.587198442 | +0.000197837 | 7.4% |
| Also restore original response projection/normalization | 0.587368579 | +0.000170137 | 6.4% |
| Also restore original teacher family input | 0.588573651 | +0.001205072 | 45.4% |

Total recovered difference: **0.002656980**. Duration explains 22.9%; cell-population/bag construction explains 17.9%; the remaining coupled teacher inputs explain 59.2%. Recomputing OT/residuals on the same original cells contributes only **+0.000000028**. The reported population effect includes the consequent OT and deterministic bag selection; it does not show that the additional cells are intrinsically poor quality.

## Full teacher-input factorial

Zero denotes a rebuilt component; a restored component uses its exact original modern counterpart. All eight corners use the same original FIT cells, teacher epoch25 and identical rebuilt student stack.

| Restored teacher components | Mean TUNE PD | Mean HOLD PD | Change from all-rebuilt inputs |
|---|---:|---:|---:|
| None | 0.364629416 | 0.587000605 | +0.000000000 |
| Family input only | 0.363850344 | 0.586349777 | -0.000650828 |
| Response projection only | 0.364666308 | 0.586920412 | -0.000080193 |
| Reconstruction targets/decoder only | 0.364780230 | 0.587198442 | +0.000197837 |
| Family input + response projection | 0.363973870 | 0.589809564 | +0.002808959 |
| Family input + targets/decoder | 0.364345851 | 0.586550613 | -0.000449992 |
| Response projection + targets/decoder | 0.364680717 | 0.587368579 | +0.000367974 |
| All three | 0.364565431 | 0.588573651 | +0.001573046 |

The family×projection interaction is **+0.003539980 HOLD**, while the three-way interaction is **-0.001687079**. Consequently, single-factor results cannot explain the endpoint by simple addition. The family+projection arm reaches **0.589809564**, but its TUNE is lower; it is a diagnostic result, not a production selection. The TUNE winner within this factorial is original targets/decoder only (mean HOLD 0.587198442).

The complete saturated interaction coefficients and symmetric Shapley allocation are in [factorial_accounting.json](../../../archive/reports/direct_mil_gap/teacher_interactions/teacher-interactions-36304741914-1/factorial_accounting.json). The symmetric allocation is not a uniquely determined biological cause.

## Teacher initialization sensitivity

Each teacher seed is paired between original and fully rebuilt/restored-cell teachers, and averaged over the same three student seeds. Teacher25 and student16 are fixed. No individual teacher seed is selected.

| Teacher seed | Original TUNE | Rebuilt TUNE | Original HOLD | Rebuilt HOLD | Rebuilt − original HOLD |
|---|---:|---:|---:|---:|---:|
| 123460 | 0.364565431 | 0.364322780 | 0.588573651 | 0.586524609 | -0.002049042 |
| 123461 | 0.364460018 | 0.363199963 | 0.587324014 | 0.586957978 | -0.000366036 |
| 123462 | 0.364046646 | 0.364097567 | 0.586846396 | 0.585574173 | -0.001272223 |

Across all nine teacher/student seed pairs: original **TUNE 0.364357365, HOLD 0.587581354**; rebuilt **TUNE 0.363873437, HOLD 0.586352253**. Rebuilt loses **-0.001229100 HOLD**. The canonical teacher overstated the typical loss; the sign repeats for all three teacher seeds. Three teacher seeds are a limited robustness check, not a precise population estimate.

## Coordinate-frame diagnostic

FIT-only orthogonal Procrustes maps preserve all rebuilt input information and inner products, while aligning the new axes to the original axes. Applied to restored-cell bags and otherwise fully rebuilt teachers:

| Aligned axes | Mean TUNE PD | Mean HOLD PD | Change from unaligned |
|---|---:|---:|---:|
| unaligned | 0.364322780 | 0.586524609 | +0.000000000 |
| identity_frame | 0.363690918 | 0.586195154 | -0.000329455 |
| response_frame | 0.363917380 | 0.586151248 | -0.000373361 |
| both_frames | 0.363953745 | 0.586924661 | +0.000400052 |

After the best orthogonal alignment, relative FIT input error remains 29.5% for the family input and 41.3% for the response bags. Thus the rebuilt inputs differ beyond rotation alone. Aligning both axes recovers +0.000400052 HOLD but lowers TUNE, so it is not adopted.

## What this establishes

- Original training-loop math, constructor, donor-key extraction and original residual inputs reproduce exactly. A hidden implementation mismatch does not explain this regression.
- Extending the teacher from25 to40 epochs was an identifiable confound and hurt HOLD. Earlier10 epochs win that duration panel on TUNE but do not win HOLD; HOLD is not used to override selection.
- Restoring the additional treated FIT cells causes a smaller conditional loss. Most of the canonical regression remains after matching the old population.
- That remainder is accounted for by jointly changing the teacher family geometry, privileged response projection/normalization and reconstruction targets. Their interaction is large and non-monotonic.
- The loss is sensitive to teacher RNG, yet repeats in sign across all three tested teacher seeds. Pure coordinate rotation does not solve it.
- These measurements do not establish a universal preference for the old cell population or a production benefit from a HOLD-winning/TUNE-losing hybrid. The modern descriptor reconstruction is evaluated separately.

## Provenance and execution

| Experiment | Actions run | Executed commit | Viper revision | Replay maximum error |
|---|---|---|---|
| screen | [36303982311](https://github.com/pvd232/rico-rebuild/actions/runs/36303982311) | `4838c74442185cdafcf47df21b5251b7fb99272f` | `c96b6b289a3abc558095c1b576d68c0668ada9d6b8ac7570b656611cb5b68880` | 0.0 |
| interactions | [36304741914](https://github.com/pvd232/rico-rebuild/actions/runs/36304741914) | `712f6a6f8bd34e09b5ddeeb0aa417fb878db55c8` | `acd8e8a9714c117388b822efa0e94c6de185866ccd4d0ae9e8746f2952b80081` | 0.0 |
| seeds | [36305056518](https://github.com/pvd232/rico-rebuild/actions/runs/36305056518) | `e01c1c731b9b42d3bbfb08968b0d9c3c0a42f3a9` | `84aaae41004bfd9c289fa61a8ca4a4e147abb27c9ff58ad6ec43f2e2b7b4a81d` | 0.0 |
| frames | [36305454099](https://github.com/pvd232/rico-rebuild/actions/runs/36305454099) | `87027b86fb6362c0c55d0854ca224fc073ec5f5d` | `46539c356a535b6b38897e7d19f22967c14ed31f75fb19768f22312491ca81dd` | 0.0 |

Run36304499379 stopped before training because the bag hash lived in the inherited protocol rather than the flat manifest. Run36304547365 trained the teachers and eight students but the runner disk filled before completion. The repaired run reused immutable files through hard links and completed the same protocol. Only re-downloadable package caches were removed; experiment inputs and outputs were preserved. Identical immutable input copies were subsequently hard-linked after SHA256 comparison. These failures did not change fitting, selection or the hypotheses.

Every completed new arm is listed in [TEACHER_ALL_ARMS.md](TEACHER_ALL_ARMS.md), including HOLD under both the adopted and original scoring truth. Full loss terms, identity ranks, cosine/alignment, donor entropy/concentration, query-only HOLD, artifact hashes and per-arm legality flags are retained in each run’s results.json. FIT-only fitting: yes; TUNE-only selection: yes; FIT+TUNE refit: no; new-arm HOLD truth before freeze: no.
