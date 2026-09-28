# Low-rank optimization: fixed-finalist confirmation

## Interpretation and decision

Keep the locked full-matrix model at 32 student epochs. No finalist met the prespecified confirmation criterion, and the frozen receipt and both pointers are unchanged.

Rank 8 with student scale 1, metric/student ratio 0.1, and 64 epochs had the highest pooled six-pair HOLD (0.579272052). Its advantage over the tuned full-matrix control at 48 epochs was only +0.000010951. On the five confirmation pairs, rank 8 was below that control by 0.000036362; rank 16 was below by 0.000056488. Both low-rank finalists and the full-matrix extension won only 2/5 confirmation pairs against the locked 32-epoch baseline. Thus the screen's 0.580241390 does not establish a reliable improvement.

The paired direction is strongly associated with student initialization: all three selected configurations improved for student seed 123460 across all three teacher seeds, and all three worsened for student seed 123461 across all three teachers. Longer training did not resolve that sensitivity. The single-pair screen favored the original student schedule; half-rate trajectories underfit within the tested duration, while double-rate trajectories peaked earlier and declined. These are observations within this sweep, not a claim that every untested schedule will behave similarly.

The metric is an identity-plus-low-rank update, W = I + U V^T; it remains a 192D metric rather than a rank-r output bottleneck. The geometric penalty 0.1 acts on the effective W. The absolute temperature schedule was held fixed while student and factor rates changed.

All 105 screen and 70 confirmation checkpoints replayed exactly in fresh processes. Cloud persistence was hash-verified. No historical-predictor targets or ensembles were used.

The student-rate/metric-rate/epoch screen selected one endpoint for each rank and a tuned full-matrix control on teacher123460/student123460. Confirmation trained five other pairs without reselecting endpoints. All models remain single predictors learned from measured FIT responses.

| Panel | Model | Student scale | Metric ratio | Epoch | Mean HOLD | Change vs locked | Change vs tuned full | Mean TUNE | HOLD wins vs locked |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| confirmation | locked | 1.0 | 0.03 | 32 | 0.579005228 | +0.000000000 | -0.000109318 | 0.349158340 | 0/5 |
| confirmation | full_tuned | 1.0 | 0.03 | 48 | 0.579114546 | +0.000109318 | +0.000000000 | 0.349247965 | 2/5 |
| confirmation | rank8 | 1.0 | 0.1 | 64 | 0.579078185 | +0.000072957 | -0.000036362 | 0.349088511 | 2/5 |
| confirmation | rank16 | 1.0 | 0.03 | 64 | 0.579058058 | +0.000052831 | -0.000056488 | 0.349075272 | 2/5 |
| pooled | locked | 1.0 | 0.03 | 32 | 0.579083182 | +0.000000000 | -0.000177919 | 0.349118717 | 0/6 |
| pooled | full_tuned | 1.0 | 0.03 | 48 | 0.579261101 | +0.000177919 | +0.000000000 | 0.349225971 | 3/6 |
| pooled | rank8 | 1.0 | 0.1 | 64 | 0.579272052 | +0.000188871 | +0.000010951 | 0.349059575 | 3/6 |
| pooled | rank16 | 1.0 | 0.03 | 64 | 0.579235478 | +0.000152296 | -0.000025623 | 0.349056697 | 3/6 |

| Model | Teacher | Student | HOLD | Change vs locked | Change vs tuned full | TUNE |
|---|---|---|---:|---:|---:|---:|
| locked | 123460 | 123460 | 0.579472950 | +0.000000000 | -0.000520923 | 0.348920602 |
| locked | 123460 | 123461 | 0.579555326 | +0.000000000 | +0.000117006 | 0.350082984 |
| locked | 123461 | 123460 | 0.579063726 | +0.000000000 | -0.000596420 | 0.347799010 |
| locked | 123461 | 123461 | 0.578960131 | +0.000000000 | +0.000129999 | 0.349760114 |
| locked | 123462 | 123460 | 0.579002327 | +0.000000000 | -0.000487233 | 0.348204787 |
| locked | 123462 | 123461 | 0.578444630 | +0.000000000 | +0.000290056 | 0.349944805 |
| full_tuned | 123460 | 123460 | 0.579993873 | +0.000520923 | +0.000000000 | 0.349115997 |
| full_tuned | 123460 | 123461 | 0.579438320 | -0.000117006 | +0.000000000 | 0.350047767 |
| full_tuned | 123461 | 123460 | 0.579660146 | +0.000596420 | +0.000000000 | 0.347950403 |
| full_tuned | 123461 | 123461 | 0.578830132 | -0.000129999 | +0.000000000 | 0.349676723 |
| full_tuned | 123462 | 123460 | 0.579489560 | +0.000487233 | +0.000000000 | 0.348531478 |
| full_tuned | 123462 | 123461 | 0.578154573 | -0.000290056 | +0.000000000 | 0.350033456 |
| rank8 | 123460 | 123460 | 0.580241390 | +0.000768440 | +0.000247518 | 0.348914892 |
| rank8 | 123460 | 123461 | 0.579225257 | -0.000330069 | -0.000213063 | 0.349767003 |
| rank8 | 123461 | 123460 | 0.579825333 | +0.000761607 | +0.000165187 | 0.347967022 |
| rank8 | 123461 | 123461 | 0.578588918 | -0.000371213 | -0.000241214 | 0.349373240 |
| rank8 | 123462 | 123460 | 0.579784463 | +0.000782136 | +0.000294903 | 0.348533071 |
| rank8 | 123462 | 123461 | 0.577966951 | -0.000477679 | -0.000187622 | 0.349802221 |
| rank16 | 123460 | 123460 | 0.580122574 | +0.000649624 | +0.000128701 | 0.348963820 |
| rank16 | 123460 | 123461 | 0.579238699 | -0.000316627 | -0.000199621 | 0.349741852 |
| rank16 | 123461 | 123460 | 0.579701439 | +0.000637713 | +0.000041293 | 0.347959346 |
| rank16 | 123461 | 123461 | 0.578636042 | -0.000324089 | -0.000194090 | 0.349334639 |
| rank16 | 123462 | 123460 | 0.579691913 | +0.000689586 | +0.000202353 | 0.348529046 |
| rank16 | 123462 | 123461 | 0.578022199 | -0.000422431 | -0.000132374 | 0.349811476 |

Confirmation criterion (positive five-pair mean, at least4/5 wins vs locked): {"locked": false, "full_tuned": false, "rank8": false, "rank16": false}. This criterion addresses the frozen recipe; the tuned-full comparison is necessary to judge whether low rank itself is useful.

Confirmation source `400231ab8967754feabab5ae711d857ff33514e2`. [Run](https://github.com/pvd232/rico-rebuild/actions/runs/36493113856). Cloud revision `38e3ab1354796b8ffe1bc369e1c1274ca7a86e5f4c8073effeb8a28a8620ef02`. All 70 confirmation checkpoints replayed, maximum error 0.0; all 380 cloud files verified.

- [Screen and complete grid](LOWRANK_OPTIMIZATION_SCREEN_2026-09-28.md), [fixed selection](metric_lowrank_sweep_20260928/selection.json).
- [Confirmation receipt](metric_lowrank_sweep_confirm_20260928/receipt.json), [all finalist checkpoint hashes](metric_lowrank_sweep_confirm_20260928/finalist_checkpoints.json), [decisions](metric_lowrank_sweep_confirm_20260928/decision.json).
- [Student/metric loss and gradient traces](metric_lowrank_sweep_confirm_20260928/student_loss_and_metric_trajectories.csv), [teacher loss traces](metric_lowrank_sweep_confirm_20260928/teacher_loss_trajectories.csv).

HOLD is adaptive development data. The six-pair mean includes the screen pair; the five-pair confirmation is reported separately. Repeated seeds do not create an independent perturbation test population. No ensemble, best-seed selection, historical-predictor targets, or automatic frozen-recipe change.
