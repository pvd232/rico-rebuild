# Complete MIL response-population alignment

The student architecture is retained, but its weights are retrained. The complete response-path rebuild is finished. It does **not** restore the historical 0.608486 HOLD result. The canonical Family64-only increment is positive, while the subsequent teacher-stage rebuild lowers HOLD. Model/checkpoint selection remains TUNE-only.

The fully aligned epoch **16** candidate has canonical TUNE **0.365214525**, canonical HOLD **0.586394053**, and three-seed mean HOLD **0.585916670**. Its three-seed mean TUNE is **0.364379260**, a change of **+0.000061433** versus the response-only frozen-student comparator. Mean HOLD changes by **-0.001595210**. This is a small TUNE advantage alongside a HOLD regression, not evidence of recovery toward 0.608. The canonical remaining gap is **0.022092382**.

All primary results use the adopted historical-treated/current-controls evaluation population. Original-current-truth HOLD is also reported separately; changes in evaluation truth are not model improvements. Step02 and Step03 scores coincide because this candidate adds no calibration layer.

## What was rebuilt

| Component | State |
|---|---|
| Response210 SVD basis and decoder | Exact deterministic FIT-only rebuild from run 36291627460, reused by hash |
| FIT donor values and supervised coefficient targets | Restored FIT treated population, rebuilt coefficient coordinates |
| Family64 target SVD64 | Rebuilt centered, whitened FIT-only coefficient reduction |
| Family64 predictor and MIL family similarity | Same four-source current grouped-ridge recipe refitted on the new targets |
| Teacher response SVD64 and scaling | Rebuilt uncentered FIT-only reduction; same original decoder ridge projection |
| Teacher FIT bags | All 202,537 FIT cells eligible before deterministic 192-cell maximum sampling; 172,232 selected bag cells |
| Teacher | Same architecture and objective, fresh deterministic initialization, fixed 40-epoch budget |
| Student | Same 176→256→256→128 architecture, freshly trained; three seeds and seven checkpoints |
| PPI112 | Unchanged external-only input |
| Control programs, cluster predictor, ctrl19/control20 and gene-shift ridge | Unchanged; alpha10000 and exact saved deployment predictions retained |
| Control predictor’s original Family64 input branch | Intentionally retained to preserve its frozen outputs; rebuilt Family64 is used by MIL |
| Scorer and loss | Unchanged: T=.20, family weight4, all FIT donors; coefficient MSE + .20 correlation loss + identity cosine loss |
| Response gene panel and splits | Fixed benchmark axes |

## Canonical cumulative comparison

| Change | TUNE PD | HOLD PD | Conditional HOLD change |
|---|---:|---:|---:|
| Rebuilt Response210/donors, old frozen student | 0.364328166 | 0.587778635 | +0.000000000 |
| Also retrain student against rebuilt FIT targets | 0.364332907 | 0.587850248 | +0.000071613 |
| Also rebuild Family64, retain old teacher | 0.365305202 | 0.588776315 | +0.000926067 |
| Also rebuild response64/bags/teacher; fully aligned | 0.365214525 | 0.586394053 | -0.002382262 |

Rebuilding Family64 adds **+0.000926067 HOLD** at the canonical seed. Rebuilding the teacher stage then changes HOLD by **-0.002382262** and TUNE by **-0.000090677**. These are conditional comparisons, not additive independent attributions. The teacher-stage intervention includes its response SVD, cell inputs and learned weights; this panel does not identify which of those causes the regression. Family64-only has been tested here at the canonical seed, so its gain is not yet a three-seed claim.

## Checkpoint selection

Epoch16 was selected by the highest mean TUNE across seeds 123460/123461/123462. All predictions and this ranking were frozen before opening new-arm HOLD labels. No HOLD-driven reranking or FIT+TUNE refit occurred. The teacher used a fixed 40-epoch endpoint rather than selecting its checkpoint on FIT-LOO score. Longer student training reduced mean TUNE.

| Epoch | Mean TUNE PD | Mean HOLD PD | Selected |
|---|---:|---:|---|
| 8 | 0.363820205 | 0.582788005 |  |
| 16 | 0.364379260 | 0.585916670 | Yes |
| 32 | 0.362999190 | 0.584615861 |  |
| 48 | 0.362214386 | 0.582885595 |  |
| 64 | 0.362008789 | 0.582265698 |  |
| 80 | 0.361531096 | 0.582389285 |  |
| 96 | 0.361677692 | 0.582660274 |  |

## All completed arms and checkpoints

The first delta column uses the same adopted-population canonical response-only baseline, 0.587778634603. The original-truth delta uses the exact immutable baseline 0.574751385139. Recovered fraction is separately evaluated against that original-truth historical gap; it must not be mixed with the adopted-population scores.

| Arm | Retrained? | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Δ vs 0.587779 | Original-truth HOLD PD | Original-truth Δ vs 0.574751 | Original gap recovered |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| response_frozen_s123460_e16 | No | 0.364328166 | 0.587778635 | 0.587778635 | +0.000000000 | 0.575648758 | +0.000897373 | 3.23% |
| response_s123460_e16 | Yes | 0.364332907 | 0.587850248 | 0.587850248 | +0.000071613 | 0.575728773 | +0.000977388 | 3.52% |
| family_s123460_e16 | Yes | 0.365305202 | 0.588776315 | 0.588776315 | +0.000997680 | 0.576586284 | +0.001834899 | 6.60% |
| full_s123460_e8 | Yes | 0.363845275 | 0.581890485 | 0.581890485 | -0.005888149 | 0.569644581 | -0.005106804 | -18.37% |
| full_s123460_e16 | Yes | 0.365214525 | 0.586394053 | 0.586394053 | -0.001384581 | 0.574243908 | -0.000507477 | -1.83% |
| full_s123460_e32 | Yes | 0.363250107 | 0.583628540 | 0.583628540 | -0.004150094 | 0.571405459 | -0.003345926 | -12.04% |
| full_s123460_e48 | Yes | 0.362734952 | 0.581782111 | 0.581782111 | -0.005996524 | 0.569487979 | -0.005263406 | -18.93% |
| full_s123460_e64 | Yes | 0.362301730 | 0.582008850 | 0.582008850 | -0.005769784 | 0.569713916 | -0.005037469 | -18.12% |
| full_s123460_e80 | Yes | 0.361961329 | 0.581962560 | 0.581962560 | -0.005816074 | 0.569627063 | -0.005124322 | -18.43% |
| full_s123460_e96 | Yes | 0.362984074 | 0.581811270 | 0.581811270 | -0.005967364 | 0.569436347 | -0.005315038 | -19.12% |
| response_frozen_s123461_e16 | No | 0.364646266 | 0.586408555 | 0.586408555 | -0.001370079 | 0.574236977 | -0.000514408 | -1.85% |
| full_s123461_e8 | Yes | 0.364905111 | 0.583969691 | 0.583969691 | -0.003808944 | 0.571765900 | -0.002985485 | -10.74% |
| full_s123461_e16 | Yes | 0.365401413 | 0.586125442 | 0.586125442 | -0.001653193 | 0.573901067 | -0.000850318 | -3.06% |
| full_s123461_e32 | Yes | 0.364531619 | 0.585199817 | 0.585199817 | -0.002578818 | 0.573114562 | -0.001636824 | -5.89% |
| full_s123461_e48 | Yes | 0.363681491 | 0.583807759 | 0.583807759 | -0.003970875 | 0.571545939 | -0.003205446 | -11.53% |
| full_s123461_e64 | Yes | 0.363561515 | 0.583973270 | 0.583973270 | -0.003805365 | 0.571782062 | -0.002969323 | -10.68% |
| full_s123461_e80 | Yes | 0.362706711 | 0.582820209 | 0.582820209 | -0.004958425 | 0.570550142 | -0.004201243 | -15.11% |
| full_s123461_e96 | Yes | 0.361788371 | 0.583334654 | 0.583334654 | -0.004443981 | 0.571021956 | -0.003729429 | -13.42% |
| response_frozen_s123462_e16 | No | 0.363979050 | 0.588348452 | 0.588348452 | +0.000569817 | 0.576336598 | +0.001585213 | 5.70% |
| full_s123462_e8 | Yes | 0.362710231 | 0.582503838 | 0.582503838 | -0.005274797 | 0.570273071 | -0.004478314 | -16.11% |
| full_s123462_e16 | Yes | 0.362521842 | 0.585230517 | 0.585230517 | -0.002548118 | 0.573169104 | -0.001582281 | -5.69% |
| full_s123462_e32 | Yes | 0.361215843 | 0.585019226 | 0.585019226 | -0.002759409 | 0.572970915 | -0.001780470 | -6.40% |
| full_s123462_e48 | Yes | 0.360226715 | 0.583066915 | 0.583066915 | -0.004711720 | 0.570965035 | -0.003786350 | -13.62% |
| full_s123462_e64 | Yes | 0.360163122 | 0.580814975 | 0.580814975 | -0.006963660 | 0.568559558 | -0.006191827 | -22.27% |
| full_s123462_e80 | Yes | 0.359925248 | 0.582385086 | 0.582385086 | -0.005393548 | 0.570150098 | -0.004601288 | -16.55% |
| full_s123462_e96 | Yes | 0.360260630 | 0.582834898 | 0.582834898 | -0.004943737 | 0.570483871 | -0.004267514 | -15.35% |

## Diagnostics and interpretation

| Canonical arm | FIT coefficient corr | TUNE coefficient corr | FIT teacher cosine | Family stable rank | Family pair cosine | HOLD query-only PD | Effective donors | Top donor mass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| response_frozen_s123460_e16 | 0.701311 | 0.614404 | 0.840724 | 20.415960 | 0.017576 | 0.545623 | 239.266 | 0.091109 |
| response_s123460_e16 | 0.701239 | 0.614422 | 0.840805 | 20.415960 | 0.017576 | 0.545771 | 239.045 | 0.091262 |
| family_s123460_e16 | 0.701976 | 0.616162 | 0.836245 | 21.787031 | 0.017022 | 0.545481 | 235.862 | 0.093043 |
| full_s123460_e16 | 0.704133 | 0.615364 | 0.838938 | 21.787031 | 0.017022 | 0.540552 | 237.364 | 0.088933 |

The JSON results retain per-epoch FIT/TUNE coefficient MSE and correlation loss, FIT identity loss, student-query stable rank/cosine, retrieval entropy/concentration, and family/response logit contributions for every arm. TUNE teacher alignment and identity loss are unavailable because this strict build creates no privileged TUNE teacher embedding. FIT diagnostics are in-sample identities with self-donor exclusion, not fully cross-fitted estimates. Three student seeds share one freshly trained canonical teacher, so this does not estimate teacher-initialization variability.

## Cell matching and the closed control branch

The 5,386 restored-only FIT cells were projected through the existing control program bank; shared-cell control coefficients were reused. Original Sinkhorn matching was recomputed, then each perturbation’s cell-level control barycenters were centered to its existing matched-control mean. This preserves within-perturbation cell variation while making teacher residual means agree with the response targets and keeping the adopted gene-shift reference fixed. It is an explicitly constrained reconstruction, not an unconstrained control-system rebuild.

Old-population projected OT mean replay: maximum error 0.000005722046. Restored residual mean versus rebuilt target: maximum error 0.000003680587. The anchoring correction had response64 RMS 0.010040264 and maximum absolute value 0.472686768. No control program, cluster predictor, control prediction or gene-shift coefficient was refitted.

## Validation and provenance

- Original three-seed checkpoint replay: max error 0.0. Canonical original HOLD 0.574751385139.
- Unchanged Family64 builder versus cached FIT/TUNE/HOLD features: max error 0.0.
- Response-only student retraining versus preceding selected 16-epoch model: max parameter error 0.0.
- Fresh-process replay of all 26 arm/checkpoint predictions and teacher keys: max error 0.0.
- FIT-only fitting; TUNE selection only; no FIT+TUNE refit; no new-arm HOLD truth before freeze. The prior immutable baseline replay is explicitly exempted.
- Builder run [36295964634](https://github.com/pvd232/rico-rebuild/actions/runs/36295964634), commit 2588e2919d2a7e3b3755ebb2d38976e183a82885. It stopped before teacher training because two saved string arrays used object dtype.
- Continuation run [36296604190](https://github.com/pvd232/rico-rebuild/actions/runs/36296604190), commit 1699a94a47dfce45b8d0017db980a58e9070ab5f. Hash-pinned features were reused; only those string arrays were converted to Unicode, with numerical byte parity checked.
- ViperCloud revision `2a03581f8c8ac5de6627da7a430f56f69197ea480636aa35f05968627e935195`; all 177 cloud files verified (2514474027 bytes).
- Canonical selected checkpoint SHA256 `f130c2db6decc0b8fe211be85cce5b05e3519d0d53cde83130854fa2c06e8d03`.
- Canonical HOLD prediction SHA256 `1a990866cde91e078ead5f359eed7c53b929184cd390407b634f4b7b7bdae9fa`.
- Full component hashes, source references, controls freeze, prediction hashes, checkpoint curves and loss histories are under [aligned_population/aligned-population-36296604190-1](../../../reports/direct_mil_gap/aligned_population/aligned-population-36296604190-1).
- Rebuild protocol: [ALIGNED_POPULATION_PROTOCOL.md](ALIGNED_POPULATION_PROTOCOL.md).

The fully aligned candidate is recorded separately from immutable earlier candidates. Its small mean-TUNE advantage does not establish a robust improvement, and the teacher-stage regression remains a measured unresolved problem. The original old student was a useful comparator, not carried into this newly trained response-path candidate.


## Teacher checkpoint audit correction — 2026-09-27

The actual frozen reference teacher used epoch 25; the full rebuild forced epoch 40. The original teacher function exactly reproduces the rebuilt epoch 40 state (max error 0.0), so no training-loop discrepancy was found. Matching teacher epoch 25 recovers +0.000307066 canonical HOLD, reaching 0.586701119, but remains below the Family64 reference. The reference is now confirmed at mean HOLD 0.588573651 over three seeds. TUNE selects rebuilt teacher 10, with mean TUNE 0.365223662 and mean HOLD 0.585017517. See [TEACHER_CHECKPOINT_RESULTS.md](TEACHER_CHECKPOINT_RESULTS.md) for all 15 comparisons, the checkpoint confound, and the remaining TUNE/HOLD disagreement.
