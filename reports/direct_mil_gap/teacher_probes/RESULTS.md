# Aligned Direct-MIL teacher-input and cell-cap results

**Decision: retain the pinned 192-cell baseline; no replacement is promoted.** Mean HOLD remains **0.589048610**, with mean TUNE **0.365608402**. The previous pre-alignment mean HOLD 0.589992022 was not recovered; the remaining difference is -0.000943412.

All model parameters were fitted on FIT only. The restored 202537 treated cells,10576 controls, shared biological identity, response encoder/decoder/targets, donor values, control predictor and gene shift stayed fixed. HOLD is explicitly used for development selection and is not an independent test estimate. No FIT+TUNE refit and no additional Step 03 calibration.

## Canonical one-factor screen

These rows use student seed 123460 and teacher seed 123460. Compare them with canonical baseline 0.589589618, not with the three-seed mean.

| Variant | TUNE PD | HOLD PD | Matched HOLD change |
|---|---:|---:|---:|
| baseline | 0.366347762 | 0.589589618 | +0.000000000 |
| stratified | 0.366452192 | 0.589570941 | -0.000018676 |
| full210 | 0.365431878 | 0.588909057 | -0.000680560 |
| huber | 0.365226612 | 0.583311038 | -0.006278580 |
| cap384 | 0.366315625 | 0.589679279 | +0.000089661 |
| all_cells | 0.366319627 | 0.589536378 | -0.000053239 |

## Cell-cap confirmation

The same two trained teachers were reused for all three fixed student seeds. Canonical checkpoint and HOLD prediction hashes match the first cap screen exactly. No teacher was retrained for this confirmation.

| Variant | Student seed | TUNE PD | HOLD PD | Matched HOLD change |
|---|---:|---:|---:|---:|
| baseline192 | 123460 | 0.366347762 | 0.589589618 | +0.000000000 |
| baseline192 | 123461 | 0.367153821 | 0.590971020 | +0.000000000 |
| baseline192 | 123462 | 0.363323622 | 0.586585191 | +0.000000000 |
| cap384 | 123460 | 0.366315625 | 0.589679279 | +0.000089661 |
| cap384 | 123461 | 0.367239963 | 0.590863537 | -0.000107484 |
| cap384 | 123462 | 0.363216534 | 0.586414710 | -0.000170481 |
| all_cells | 123460 | 0.366319627 | 0.589536378 | -0.000053239 |
| all_cells | 123461 | 0.367289137 | 0.590945716 | -0.000025304 |
| all_cells | 123462 | 0.363291630 | 0.586388980 | -0.000196212 |

| Variant | Mean TUNE PD | Mean HOLD PD | Paired mean HOLD change |
|---|---:|---:|---:|
| baseline192 | 0.365608402 | 0.589048610 | +0.000000000 |
| cap384 | 0.365590708 | 0.588985842 | -0.000062768 |
| all_cells | 0.365633465 | 0.588957025 | -0.000091585 |

The canonical 384-cell improvement was not consistent across student seeds. All-cell training is feasible but did not improve mean HOLD. These bounded tests do not support the 192-cell cap as the explanation for the remaining alignment gap.

## FIT diagnostics and interpretation

- The cap affects 288 of 1427 perturbations. The 192-cell bags contain 172232 cells;384 contains 195866; all-cell training contains 202537. The largest bag has 1996 cells. Peak allocated CUDA memory was 0.883 GB for 384 and 3.421 GB for all cells.
- Restored cells have mean 210-coefficient RMS magnitude 0.716523, versus 0.405187 for retained cells (1.768x). This is descriptive and does not separate biological response from technical noise.
- The discarded 146 directions contain 23.47% of cell-coefficient energy per perturbation on average. Random split halves have mean cosine 0.460844 in those directions. Both halves share the frozen control-anchor construction, so this is not independent biological validation.
- Across capped perturbations, standardized bag-mean RMSE was 0.109075 for deterministic sampling,0.108808 averaged across three alternate uniform bags and 0.107701 across three stratified bags. The stratified reduction is about 1.3%; it did not improve canonical HOLD.
- Baseline pooling attention was broad: mean top 1 mass 0.021076 and mean Simpson effective-cell count 113.705. Alternate 192-cell bags had mean teacher-key cosine about 0.982 against the pinned bags. Baseline sampled 4221 of the 5386 restored cells; canonical stratified sampling included 4256.
- Full 210-D input improved mean training head coefficient MSE from 0.562503 to 0.435046, while FIT student-to-teacher cosine fell from 0.827351 to 0.788697 and HOLD declined. This suggests a harder teacher representation for the fixed student recipe to match, rather than an inability to fit the teacher targets. It does not establish that 210-D inputs can never help.
- Huber worsened canonical HOLD by 0.006279. Its standardized head MSE rose to 0.782472. The tested loss was 2*Huber(delta 1), matching MSE local curvature; only the head coefficient loss changed. No conclusion about whether restored cells are technical outliers follows from this result.

## Matched gradient diagnostic

The final diagnostic uses the same 32 FIT perturbations, each frozen epoch 25 checkpoint, its saved full key bank and no optimizer update. Norms below refer only to parameters affecting the teacher keys; coefficient-head-only parameters are excluded. These are diagnostic samples, not population averages or norms of a summed gradient.

| Variant | Coefficient reconstruction | Gene MSE | Retrieval MSE | Weighted retrieval correlation |
|---|---:|---:|---:|---:|
| baseline | 0.310646 | 0.002078 | 0.111247 | 0.027252 |
| stratified | 0.308856 | 0.001994 | 0.110856 | 0.026960 |
| full210 | 0.326093 | 0.001716 | 0.115549 | 0.028273 |
| huber | 0.118854 | 0.001093 | 0.113999 | 0.023631 |
| cap384 | 0.309883 | 0.002069 | 0.109973 | 0.027590 |
| all_cells | 0.312340 | 0.002054 | 0.110504 | 0.027117 |

In the Huber arm, retrieval-MSE gradient magnitude remained comparable to reconstruction, whereas gene-MSE gradients were small. Relative to baseline, the reconstruction gradient shrank substantially while the retrieval gradient stayed similar. Thus the change materially shifted the loss balance; the unchanged gene MSE was not dominating this matched diagnostic.

## Verification and provenance

- All three frozen baseline predictions replayed exactly. The instrumented baseline teacher state at epoch 25 and canonical student state at epoch 16 reproduced the originals tensor-for-tensor.
- Rebuilt 64-D bags were bit-exact. Direct 210 residual means matched the pinned coefficient targets within 3.904104e-6; their projection matched the separately rebuilt 64 coordinates within 7.843971e-5. The expanded layer initial preactivation error was 3.165007e-5. Full 210 was constructed from raw FIT residuals with the pinned encoder, never from 64-D bags.
- Every completed new student prediction and teacher key bank replayed exactly in a separate process; maximum absolute error 0.0. All published cloud artifacts were verified. The teacher seed is fixed; the three-seed confirmation varies the student seed only.
- Run 36531267035 failed before fitting because the Viper destination directory was initialized too late. Commit `c7de4cf` corrected that ordering; successful run 36531507818 reused the earlier verified cell rebuild. No numerical result was discarded or repeated because of that setup failure.

| Run | Purpose | Code commit | Exact replay arms | Viper revision |
|---|---|---|---:|---|
| [36530756724](https://github.com/pvd232/rico-rebuild/actions/runs/36530756724) | Canonical screen and FIT diagnostics | `e4aee6ae6b9708d76f1862ac12a1d0df7d483b3e` | 4 | `13e11da68448d166a2135f237523d6f4905e690d402595054bf2e652264cb7ff` |
| [36531507818](https://github.com/pvd232/rico-rebuild/actions/runs/36531507818) | 384/all-cell canonical screen | `c7de4cfd7ab566b7da16335eac60e05244caaeb4` | 2 | `463b4c490e140087231675d7b95e32f8af9c287acdfd887722ffebd517a05aaf` |
| [36531836692](https://github.com/pvd232/rico-rebuild/actions/runs/36531836692) | Three-seed cap confirmation and grouped gradients | `ce87a63df96d1e284dbe779d73b29479b7f55439` | 6 | `fa3c5242a8a81c725f98359c5fb566f1659a4ee030ee2ba4e1a596ce96f4c76f` |

Each run folder contains raw seed-level scores, loss histories, grouped diagnostics where applicable, checkpoint/prediction/input hashes, exact replay checks and the complete Viper reference. Numerical checkpoint and prediction paths are `experiments/direct_mil_press_graph/<run>/variants/<variant>/` and `experiments/direct_mil_press_graph/<run>/arms/<arm>/`; the saved cell bags are under `inputs/`.

Retained receipt: [`frozen_direct_mil_aligned_retuned_candidate_2026-09-29.json`](../../../configs/frozen_direct_mil_aligned_retuned_candidate_2026-09-29.json), originally pinned at `120b508c5da2dce50053b09b8682786ec2db8748`. No combined variant was run because the individual probes did not produce a confirmed gain.

Follow-up: [all-cell normalization and added-cell attention](../all_cell_followup/RESULTS.md) documents the three-seed normalization comparison and the overlap of the original192 and384-cell samples.
