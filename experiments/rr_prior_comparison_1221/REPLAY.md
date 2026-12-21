# Ridge Family64 with residual reliability on rebuilt responses

We trained a fresh teacher and predictor for each of three paired seeds per input. The primary results use the rebuilt baseline of 10,462 controls for FIT, TUNE and HOLD. Both input sets use the same 1,703 FIT perturbations, 82 TUNE perturbations and 272 HOLD perturbations. [Input checks](fit_audit.json) verify every FIT loss target and TUNE response. The [paired audit](replay.json) checks the initial teacher, response basis and shared minibatch streams.

We selected each checkpoint by peak TUNE Pearson Δ before the reliability adjustment. We then applied residual reliability with scale 0.75 on both splits, computing the mean of the per-perturbation correlations over 5,000 genes. We reproduced the unadjusted TUNE predictions and adjusted HOLD predictions exactly. HOLD has informed development. The highest individual HOLD score is descriptive. Each three-seed mean gives equal weight to the three separately trained models.

## Rebuilt targets

| Input | Seed | Epoch | TUNE | HOLD | VIPER run |
|---|---:|---:|---:|---:|---|
| Six physical sources | 123464 | 11 | 0.673539 | 0.633560 | [01MACXYX43ZVCQ6VCZ1EKGH4F2](../ridge_family64_rr_e05_s123464/runs/ridge_family64_rr_e05_s123464/01MACXYX43ZVCQ6VCZ1EKGH4F2/resolved.yaml) |
| Six physical sources | 123465 | 5 | 0.669871 | 0.630286 | [01MAD1355KT185R1XWPBEWDBK5](../ridge_family64_rr_e05_s123465/runs/ridge_family64_rr_e05_s123465/01MAD1355KT185R1XWPBEWDBK5/resolved.yaml) |
| Six physical sources | 123466 | 7 | 0.671274 | 0.631961 | [01MAD1FRR49C1V7BAFVYCM67EC](../ridge_family64_rr_e05_s123466/runs/ridge_family64_rr_e05_s123466/01MAD1FRR49C1V7BAFVYCM67EC/resolved.yaml) |
| **Six physical sources** | **Mean** | | **0.671561** | **0.631936** | |
| STRING v12.0 | 123464 | 6 | 0.673302 | 0.632797 | [01MACZM9GF0J6TDC9AWM0N9PD6](../rr_string112_e05_s123464/runs/rr_string112_e05_s123464/01MACZM9GF0J6TDC9AWM0N9PD6/resolved.yaml) |
| STRING v12.0 | 123465 | 8 | 0.672687 | 0.635463 | [01MAD040MTKGEBZEK5PXHTH2GR](../rr_string112_e05_s123465/runs/rr_string112_e05_s123465/01MAD040MTKGEBZEK5PXHTH2GR/resolved.yaml) |
| STRING v12.0 | 123466 | 7 | 0.672331 | 0.633180 | [01MAD0NM1XV885A4GFK65ZH4D1](../rr_string112_e05_s123466/runs/rr_string112_e05_s123466/01MAD0NM1XV885A4GFK65ZH4D1/resolved.yaml) |
| **STRING v12.0** | **Mean** | | **0.672773** | **0.633814** | |

The [physical projection](providers_comparison.json) rebuilt from the six-source graph matched the recovered 112 features byte for byte, including every scaled value in the training input. The STRING arm uses the refreshed process graph and a different protein interaction source. The [input comparison](README.md) describes the additional unsupported process state. That difference limits causal attribution to the protein interaction source alone.

## Same saved predictions on the historical targets

This secondary check keeps each prediction fixed. We change only the array used for scoring. Training and checkpoint selection use the rebuilt targets throughout. The [comparison](target_scores.json) records both scores and each prediction digest. The [original files](../../configs/inputs/mil_frozen_bundle.json) were checked by SHA-256.

| Input | Mean TUNE | Mean HOLD |
|---|---:|---:|
| Six physical sources | 0.667418 | 0.627544 |
| STRING v12.0 | 0.668557 | 0.629557 |
| [Historical reference](../mil_residual_20261221/GRAPH.md) | 0.667906 | 0.630396 |

The comparison with the reference includes the changes to preprocessing, training inputs and selection. The historical archive provides per-perturbation scores for the reference. Those scores alone cannot recover the original prediction vectors on the rebuilt targets.

[Individual HOLD metric receipts and benchmark results](RECEIPTS.md)
