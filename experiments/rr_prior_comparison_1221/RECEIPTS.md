# VIPER verification receipts for Ridge Family64

Each score is the mean per-perturbation Pearson Δ across 272 HOLD perturbations and 5,000 genes. The evaluation uses the rebuilt reference of 10,462 controls. The score check reruns the metric on each saved prediction tensor. The separate benchmark repeats the frozen run and compares its outputs. The benchmark candidates were chosen for the highest observed HOLD within each input group, so HOLD has informed the selection.

## Candidate score receipts

| Graph | Seed | Epoch | Measured HOLD | Recomputed HOLD | Exact check |
|---|---:|---:|---:|---:|---|
| Physical | 123464 | 11 | 0.633560476427 | 0.633560476427 | [Passed](../../experiments/ridge_family64_rr_e05_s123464/runs/ridge_family64_rr_e05_s123464/01MACXYX43ZVCQ6VCZ1EKGH4F2/attempts/2/metric_verification/evaluate_response.pearson_delta.yaml) |
| Physical | 123465 | 5 | 0.630286252918 | 0.630286252918 | [Passed](../../experiments/ridge_family64_rr_e05_s123465/runs/ridge_family64_rr_e05_s123465/01MAD1355KT185R1XWPBEWDBK5/attempts/1/metric_verification/evaluate_response.pearson_delta.yaml) |
| Physical | 123466 | 7 | 0.631961125012 | 0.631961125012 | [Passed](../../experiments/ridge_family64_rr_e05_s123466/runs/ridge_family64_rr_e05_s123466/01MAD1FRR49C1V7BAFVYCM67EC/attempts/1/metric_verification/evaluate_response.pearson_delta.yaml) |
| STRING | 123464 | 6 | 0.632796881490 | 0.632796881490 | [Passed](../../experiments/rr_string112_e05_s123464/runs/rr_string112_e05_s123464/01MACZM9GF0J6TDC9AWM0N9PD6/attempts/1/metric_verification/evaluate_response.pearson_delta.yaml) |
| STRING | 123465 | 8 | 0.635463340270 | 0.635463340270 | [Passed](../../experiments/rr_string112_e05_s123465/runs/rr_string112_e05_s123465/01MAD040MTKGEBZEK5PXHTH2GR/attempts/1/metric_verification/evaluate_response.pearson_delta.yaml) |
| STRING | 123466 | 7 | 0.633180466257 | 0.633180466257 | [Passed](../../experiments/rr_string112_e05_s123466/runs/rr_string112_e05_s123466/01MAD0NM1XV885A4GFK65ZH4D1/attempts/1/metric_verification/evaluate_response.pearson_delta.yaml) |

## Selected independent benchmarks

| Graph | Seed | Definition | Result |
|---|---:|---|---|
| Physical | 123464 | [Specification](../../benchmarks/ridge_family64_rr_e05_s123464/spec.yaml) | Pending |
| STRING | 123465 | [Specification](../../benchmarks/rr_string112_e05_s123465/spec.yaml) | [Verified](../../experiments/rr_string112_e05_s123465/runs/rr_string112_e05_s123465/01MAD040MTKGEBZEK5PXHTH2GR/benchmark.result.yaml) |

The adjusted TUNE scores and arithmetic means in the [replay report](REPLAY.md) are separate calculations. These receipts cover individual HOLD results. [Machine-readable index](receipts.json) · [Cloud storage proofs for candidate artifacts](cloud_backings.json)
