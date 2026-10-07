# Typed GRN / AlphaGenome / DepMap results

**The full augmentation reached mean HOLD PD 0.6185352224 over seeds 123460/123461/123462**, versus the accepted Interaction112 baseline 0.6184216335: **+0.0001135889**. Mean TUNE rose from 0.6611412365 to 0.6613069514. No ensemble; teacher 123460 is fixed. This does not reach the earlier 0.619 mean target.

The selected formulation freezes the existing teacher, student, GenePT projection, learned scorer and readout, and learns only seven 64-to-64 residual matrices plus AG strength (28,673 trainable parameters). The original six jointly trained continuation arms are disclosed below. No production pointer was changed.

| Student seed | Frozen baseline HOLD | Full augmentation HOLD | Difference | Full TUNE |
|---|---:|---:|---:|---:|
| 123460 | 0.617087521 | 0.617263926 | +0.000176406 | 0.661136610 |
| 123461 | 0.619516381 | 0.619678393 | +0.000162012 | 0.662427695 |
| 123462 | 0.618660999 | 0.618663348 | +0.000002349 | 0.660356548 |
| Mean | 0.618421634 | 0.618535222 | +0.000113589 | 0.661306951 |

All three HOLD differences are positive; seed 123462 is essentially unchanged. Seed 123461 TUNE differs by -0.000008615, within the user-authorized near-tie treatment. These are student-seed robustness results with a fixed teacher, not a new untouched test set.

## What each component contributed

| Eight-epoch continuation, seed 123460 | TUNE PD | HOLD PD | HOLD vs continued control |
|---|---:|---:|---:|
| control | 0.659705097 | 0.616405183 | +0.000000000 |
| depmap | 0.659645237 | 0.616543366 | +0.000138184 |
| grn | 0.659793380 | 0.616445556 | +0.000040373 |
| grn_depmap | 0.659729186 | 0.616569822 | +0.000164639 |
| grn_ag | 0.659795403 | 0.616445246 | +0.000040063 |
| grn_ag_depmap | 0.659731553 | 0.616569293 | +0.000164110 |

Joint continuation reduced the archived baseline HOLD by 0.000682338. GRN+DepMap recovered about 0.000165 against that continued control. A targeted follow-up therefore froze all existing weights and trained only the added branches. This change removed the continuation regression on the screen seed and was then checked on the other two seeds.

| Frozen-backbone formulation | Three-seed TUNE | Three-seed HOLD |
|---|---:|---:|
| grn_depmap_frozen | 0.661304076 | 0.618534751 |
| grn_ag_depmap_frozen | 0.661306951 | 0.618535222 |

**AG adds only +0.000000472 mean HOLD and +0.000002875 mean TUNE over GRN+DepMap. This is effectively score-neutral.** It is implemented and trainable; these runs do not demonstrate useful TF-specific signal. The conditional wrong-TF training control was not triggered because no meaningful independent AG benefit appeared. The tested modulation is deliberately conservative, so this is not a verdict on stronger AG weighting or other regulatory windows.

## Gradient and magnitude evidence

- Twelve trained checkpoints replay exactly in fresh processes, with zero prediction-array error.
- Initial augmented predictions equal the baseline exactly. Query/withheld-response poisoning leaves new graph inputs and predictions unchanged. Direct masked KNN matches the optimized implementation.
- All seven zero-initialized output projections receive first-step gradients. AG strength receives a nonzero derivative after a projection update; it is not a dead gate.
- The selected frozen runs preserve all 18 original state tensors exactly. The teacher is reused unchanged.
- No nonfinite values, magnitude stops or gradient clipping in any successful arm. Maximum total gradient L2 was 0.366951 in joint continuation and 0.0398635 in the selected frozen runs (clip threshold 5).
- Selected final eta values are 0.0357744, 0.0315354, 0.0310139. Maximum observed training edge multipliers are 1.035019, 1.030885, 1.030309.
- Largest per-branch batch output/base norm ratio is 0.131763. This ratio is a batch Frobenius norm, not a per-node bound.
- Raw cached promoter means reach 17004.625; log1p reaches 9.7413; standardized features reach 17.2426. The bounded gate prevents directly injecting those raw magnitudes into response64.
- On the final fixed 128-query probes of the confirmation runs, available-edge standardized logits have RMS 1.44989, maximum absolute 3.11038, and no absolute logit above 5. Their gradient RMS is 1.56e-7 to 1.69e-7.

Final fixed-probe parameter-gradient L2 ratios for seed 123461 (group L2 / total L2; these ratios do not sum to one):

| Parameter group | Gradient L2 | L2 ratio | Gradient / parameter norm |
|---|---:|---:|---:|
| AG_strength | 0.000168491 | 0.0115 | 0.00534291 |
| relation/activation_down | 0.000621078 | 0.0425 | 0.00146424 |
| relation/activation_up | 0.00595672 | 0.4081 | 0.0158544 |
| relation/depmap | 0.0115254 | 0.7895 | 0.0311041 |
| relation/repression_down | 0.000382709 | 0.0262 | 0.000897701 |
| relation/repression_up | 0.00245291 | 0.1680 | 0.00666148 |
| relation/unsigned_down | 0.000825336 | 0.0565 | 0.00192766 |
| relation/unsigned_up | 0.0061255 | 0.4196 | 0.0156267 |

AG strength's signed gradient is dominated by the teacher-alignment objective (78.0%–93.1% across final probes). Gene-prediction losses and exact reconstruction also contribute. This diagnoses objective emphasis; it does not establish why the HOLD effect is near zero.

Diagnostics retain each relation's response/GenePT message, residual norm and gradient, parameter-relative gradient, actual update norm, signed eta gradient, per-loss gradient and per-step clipping factor. AG logs promoter/log1p/standardized/protein/edge-support/multiplier values and sensitivities. All 306 per-channel arrays are retained at epochs 0/1/4/8 and the first training batch of each epoch. Frozen-input gradients are sensitivities, not updates to AlphaGenome. Active-edge summaries were added for confirmation to avoid dilution by padded or unavailable edges.

## Error profile

Mean HOLD differences below compare the whole frozen augmentation against its original frozen baseline. These are descriptive subgroups, and overlapping HGNC families are not independent tests.

| True-response magnitude quartile | Perturbations | Mean PD difference |
|---|---:|---:|
| response_Q1 | 68 | +0.000324660 |
| response_Q2 | 68 | +0.000006416 |
| response_Q3 | 68 | +0.000186929 |
| response_Q4 | 68 | -0.000063649 |

Larger positive HGNC-family differences (n ≥ 10): RNA-binding motif containing +0.0008214 (n = 12), spliceosomal P complex +0.0007522 (n = 10). MicroRNA protein-coding host genes regress -0.0001270 (n = 20). The weakest response quartile improves most; the strongest quartile regresses slightly.

The 65 HOLD perturbations with AG-covered edges gain +0.0004034 from the full augmentation. This cannot be attributed to AG: removing AG changes overall mean PD by less than 5e-7.

## Reproduction and scope

Historical treated cells, current 5-MAD controls, 1703/82/272 split, 5000 genes, Family64+Interaction112, C304 scorer, farthest192 teacher, donor withholding and frozen calibration are unchanged. Curated GRN provides 319 activation, 74 repression and 480 unsigned edges; DepMap has 63,178 directed binary edges. AG maps 576 curated edges across 28 regulators. Exact cache bytes and source identifiers are authenticated. The historical AG API version remains unrecorded.

- [Screen: six arms](https://github.com/pvd232/rico-rebuild/actions/runs/36642732215)
- [Frozen-backbone follow-up: two arms](https://github.com/pvd232/rico-rebuild/actions/runs/36643008816)
- [Canonical-seed confirmation: four checkpoints](https://github.com/pvd232/rico-rebuild/actions/runs/36643191914)
- [Protocol](PROTOCOL.md)
- [Verification and numerical evidence](../../../../archive/reports/direct_mil_gap/ag_relations/verification_summary.json)
- [Pinned evaluated candidate](../../../../archive/configs/evaluated_mil_typed_priors_2026-09-29.json)

Viper revisions (bucket mantra-mlfg-prod-uscentral1-8e7a; owner pvd232; workspace rico_rebuild):

- 36642732215-1: `3380a809dc8f0f0492f0a606d5fb75073c6aee135105f9c918d49655a01b76e5`; verified=True.
- 36643008816-1: `cfceaa3cab514885338ee9a71513586e90e4a2a6bcbb60aad65e21757b67b21c`; verified=True.
- 36643191914-1: `44c96c67583735608a4abe6727ee77d7612c81f008df9cb18f01a779d6579973`; verified=True.

All 12 checkpoints, predictions and detailed diagnostics are archived. Two earlier attempts stopped before training: historical SARS/QARS identifier ambiguity, then a duplicate FIT_reliability basename in the cloud manifest. Both were resolved using existing authenticated identities/artifact hashes; neither produced a training result.

## Closeout

The experimental work is complete. [Closeout receipt](../../../../archive/reports/direct_mil_gap/ag_relations/closeout.json) checks the
three-seed aggregates, all 12 exact replays, and all three authenticated cloud
archives. The evaluated-candidate receipt SHA256 is
`ac718331783f8b9321f2eead283c68de9ffac32304d54134834082a22925d502`.
Model and training computations are unchanged from the successful confirmation;
subsequent edits package results and clarify reporting labels.

The code and evidence are handed off through
[PR #4](https://github.com/pvd232/rico-rebuild/pull/4) into
`experiment/direct-mil-expanded-recovery-20260929`. The experiment has no
remaining training runs. The candidate is archived for explicit use; this
closeout does not change a production model pointer.
