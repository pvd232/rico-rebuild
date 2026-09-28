# Low-rank rate and epoch screen

One fixed teacher/student pair (123460/123460). This screen selects hyperparameters and endpoints; it is not a multi-seed score estimate. Student scales 0.5/1/2 cross metric/student ratios 0.03/0.1/0.3 for both ranks. Absolute temperature schedule and effective-W penalty 0.1 remain fixed. Three full-matrix controls test student scale and duration.

Locked one-pair reference at epoch32: HOLD **0.579472950**, TUNE **0.348920602**.

| Setting | Rank | Student scale | Metric/student ratio | HOLD@16 | HOLD@32 | HOLD@48 | HOLD@64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| r0_s05_m003 | 0 | 0.5 | 0.03 | 0.574741970 | 0.576144536 | 0.577052167 | 0.577976922 |
| r0_s1_m003 | 0 | 1.0 | 0.03 | 0.578645507 | 0.579472950 | 0.579993873 | 0.579930384 |
| r0_s2_m003 | 0 | 2.0 | 0.03 | 0.579818424 | 0.579611833 | 0.579185283 | 0.578020354 |
| r8_s05_m003 | 8 | 0.5 | 0.03 | 0.574507261 | 0.575986268 | 0.576955287 | 0.577917986 |
| r8_s05_m01 | 8 | 0.5 | 0.1 | 0.574581178 | 0.576051968 | 0.577016539 | 0.577982710 |
| r8_s05_m03 | 8 | 0.5 | 0.3 | 0.574790625 | 0.576223495 | 0.577160091 | 0.578127614 |
| r8_s1_m003 | 8 | 1.0 | 0.03 | 0.578615690 | 0.579483139 | 0.580066439 | 0.580149779 |
| r8_s1_m01 | 8 | 1.0 | 0.1 | 0.578706362 | 0.579589966 | 0.580171989 | 0.580241390 |
| r8_s1_m03 | 8 | 1.0 | 0.3 | 0.578848188 | 0.579684961 | 0.580113088 | 0.579946136 |
| r8_s2_m003 | 8 | 2.0 | 0.03 | 0.580029104 | 0.580038758 | 0.579928345 | 0.579100258 |
| r8_s2_m01 | 8 | 2.0 | 0.1 | 0.580122180 | 0.580069157 | 0.579810746 | 0.578762739 |
| r8_s2_m03 | 8 | 2.0 | 0.3 | 0.579643900 | 0.579319365 | 0.578817097 | 0.577668493 |
| r16_s05_m003 | 16 | 0.5 | 0.03 | 0.574536804 | 0.576008183 | 0.576971214 | 0.577928816 |
| r16_s05_m01 | 16 | 0.5 | 0.1 | 0.574672706 | 0.576111153 | 0.577049037 | 0.577992093 |
| r16_s05_m03 | 16 | 0.5 | 0.3 | 0.574944562 | 0.576243228 | 0.577062161 | 0.577926604 |
| r16_s1_m003 | 16 | 1.0 | 0.03 | 0.578623676 | 0.579482104 | 0.580055769 | 0.580122574 |
| r16_s1_m01 | 16 | 1.0 | 0.1 | 0.578681837 | 0.579517396 | 0.580042498 | 0.580013710 |
| r16_s1_m03 | 16 | 1.0 | 0.3 | 0.578448732 | 0.579131883 | 0.579461243 | 0.579175993 |
| r16_s2_m003 | 16 | 2.0 | 0.03 | 0.579995456 | 0.579968869 | 0.579816770 | 0.578926344 |
| r16_s2_m01 | 16 | 2.0 | 0.1 | 0.579804769 | 0.579559033 | 0.579142167 | 0.577984801 |
| r16_s2_m03 | 16 | 2.0 | 0.3 | 0.579056381 | 0.578724890 | 0.578281992 | 0.577245995 |

## Fixed confirmation finalists

| Model | Setting | Epoch | Screen HOLD | Screen TUNE |
|---|---|---:|---:|---:|
| Rank8 | r8_s1_m01 | 64 | 0.580241390 | 0.348914892 |
| Rank16 | r16_s1_m003 | 64 | 0.580122574 | 0.348963820 |
| Full matrix | r0_s1_m003 | 48 | 0.579993873 | 0.349115997 |

These settings/endpoints are fixed before confirmation on the remaining five seed pairs. The final report will show confirmation-only and pooled six-pair results, including the locked reference and tuned full-matrix control. No best epoch will be reselected after confirmation.

Executed source `5fcb5a70dd65994c3e179d604fee46ddec91da7d`. [Run](https://github.com/pvd232/rico-rebuild/actions/runs/36491733153). All 105 checkpoints replayed with maximum error 0.0; all 522 cloud files verified.

- [Selection](metric_lowrank_sweep_20260928/selection.json), [receipt](metric_lowrank_sweep_20260928/receipt.json), [all HOLD/TUNE endpoints](metric_lowrank_sweep_20260928/all_endpoints.csv).
- [Rate/epoch figure](metric_lowrank_sweep_20260928/screen_grid.png), [loss and metric logs](metric_lowrank_sweep_20260928/student_loss_and_metric_trajectories.csv).
- [Protocol](direct_mil_lowrank_sweep_protocol_2026-09-28.md), [review](direct_mil_lowrank_sweep_review_2026-09-28.md).

HOLD is adaptive development data. Fixed bags and fresh FIT-response training retained. No historical-predictor targets or ensembles. Frozen recipe unchanged.
