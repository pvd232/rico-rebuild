# Slower learned metric: third-teacher confirmation

Compare matrix LR 0.03 versus 0.1 times the student LR. Temperature retains its original learned rate 0.1; Gram penalty stays 0.1. Fixed cell bags, full fading anchor, donor withholding 20%, reconstruction ridge 0.01/weight 0.1, teacher 15 and student 32 remain identical.

| Panel | Seed pairs | Reference HOLD | Slower matrix HOLD | HOLD change | Reference TUNE | Slower matrix TUNE | HOLD wins | TUNE wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| screen | 4 | 0.578820268 | 0.579263033 | +0.000442766 | 0.349031835 | 0.349140678 | 4/4 | 4/4 |
| confirmation | 2 | 0.578337847 | 0.578723478 | +0.000385631 | 0.348994201 | 0.349074796 | 2/2 | 2/2 |
| pooled | 6 | 0.578659461 | 0.579083182 | +0.000423721 | 0.349019291 | 0.349118717 | 6/6 | 6/6 |

Confirmation passed: True. The pooled result includes three teachers crossed with two students; it must not be compared directly with a four-pair baseline. No best seed or best epoch was selected.

| Teacher | Student | Reference HOLD | Slower matrix HOLD | HOLD change | TUNE change |
|---|---|---:|---:|---:|---:|
| 123460 | 123460 | 0.579120057 | 0.579472950 | +0.000352892 | +0.000242925 |
| 123460 | 123461 | 0.579252267 | 0.579555326 | +0.000303059 | +0.000063419 |
| 123461 | 123460 | 0.578524016 | 0.579063726 | +0.000539709 | +0.000123451 |
| 123461 | 123461 | 0.578384730 | 0.578960131 | +0.000575401 | +0.000005575 |
| 123462 | 123460 | 0.578668066 | 0.579002327 | +0.000334261 | +0.000093660 |
| 123462 | 123461 | 0.578007628 | 0.578444630 | +0.000437002 | +0.000067529 |

## Receipt and interpretation

The first screen found weaker geometry penalties and faster matrix learning consistently worse. A slower matrix rate gives the largest screened mean gain. This is consistent with reducing metric overfitting or limiting joint student/metric movement, but does not distinguish those mechanisms or establish that longer training at the slower rate would preserve the gain.
Temperature freezing/slowing gave much smaller gains. The response-coordinate anchor and raw 128D student alignment remain unchanged. This is one fresh predictor per checkpoint, with no previous-model imitation or prediction averaging. Cell bootstrap remains excluded: its measured half-bag consistency gain came with a consistent HOLD cost.

Confirmation source `739398ecae531e319ec8eff62e99306284d29859`. [Run](https://github.com/pvd232/rico-rebuild/actions/runs/36485820085). Cloud revision `3e128c0b897a976131476c240ab242ac9c46aa6cb2a576ca322c52f6bdf77cb9`. All 20 confirmation checkpoints replayed; maximum error 0.0. All 140 cloud files individually verified. The freshly trained third-teacher key hash matches the prior receipt.

- [Confirmation receipt](metric_rate_confirm_20260928/receipt.json), [paired decisions](metric_rate_confirm_20260928/decision.json), [full nine-setting screen](METRIC_TUNING_2026-09-28.md).
- [Candidate receipt](../configs/direct_mil_metric_rate_candidate_2026-09-28.json), [protocol and review](direct_mil_metric_rate_confirm_protocol_2026-09-28.md).
- [Student/metric traces](metric_rate_confirm_20260928/student_loss_and_metric_trajectories.csv), [teacher loss traces](metric_rate_confirm_20260928/teacher_loss_trajectories.csv), [all six pairs](metric_rate_confirm_20260928/pooled_epoch32_pairs.csv).

The candidate receipt is separate from the existing go-forward pointer. HOLD remains adaptive development data; repeated seeds are a stability check, not an independent test population.
