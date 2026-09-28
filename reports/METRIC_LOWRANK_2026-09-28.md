# Low-rank metric comparison

Matched fresh training with fixed cell bags. Both low-rank factors use the locked metric rate 0.03 times the student rate. The unchanged geometric penalty is 0.1 times ||W^T W-I||_F^2/192. Temperature learning, teacher epoch 15/student epoch 32, full fading anchor, donor withholding and reconstruction remain fixed.

| Metric | Mean HOLD | HOLD change | Mean TUNE | TUNE change | HOLD wins | TUNE wins |
|---|---:|---:|---:|---:|---:|---:|
| Full matrix | 0.579263033 | — | 0.349140678 | — | — | — |
| Rank 8 | 0.579290305 | +0.000027272 | 0.349093103 | -0.000047574 | 3/4 | 1/4 |
| Rank 16 | 0.579283726 | +0.000020693 | 0.349103920 | -0.000036758 | 3/4 | 1/4 |

Confirmation gate: mean HOLD gain >=0.0002, at least 3/4 paired wins, and worst HOLD within 0.0001 of baseline. Qualifiers: none. Frozen recipe unchanged.

| Metric | Teacher | Student | HOLD | HOLD change | TUNE change |
|---|---|---|---:|---:|---:|
| Full matrix | 123460 | 123460 | 0.579472950 | +0.000000000 | +0.000000000 |
| Full matrix | 123460 | 123461 | 0.579555326 | +0.000000000 | +0.000000000 |
| Full matrix | 123461 | 123460 | 0.579063726 | +0.000000000 | +0.000000000 |
| Full matrix | 123461 | 123461 | 0.578960131 | +0.000000000 | +0.000000000 |
| Rank 8 | 123460 | 123460 | 0.579483139 | +0.000010189 | +0.000043764 |
| Rank 8 | 123460 | 123461 | 0.579484573 | -0.000070753 | -0.000070198 |
| Rank 8 | 123461 | 123460 | 0.579161488 | +0.000097762 | -0.000034104 |
| Rank 8 | 123461 | 123461 | 0.579032020 | +0.000071889 | -0.000129758 |
| Rank 16 | 123460 | 123460 | 0.579482104 | +0.000009154 | +0.000040963 |
| Rank 16 | 123460 | 123461 | 0.579478115 | -0.000077212 | -0.000055703 |
| Rank 16 | 123461 | 123460 | 0.579159033 | +0.000095307 | -0.000025149 |
| Rank 16 | 123461 | 123461 | 0.579015653 | +0.000055522 | -0.000107142 |

## Geometry and optimization

| Metric | Trainable metric parameters | W-I Frobenius | Minimum singular value of W | Maximum singular value of W | Weighted geometry loss |
|---|---:|---:|---:|---:|---:|
| Full matrix | 36864 | 0.20465083 | 0.92807231 | 1.10131198 | 0.00009055 |
| Rank 8 | 3072 | 0.04565353 | 0.98788020 | 1.01710821 | 0.00000227 |
| Rank 16 | 6144 | 0.06696971 | 0.98338208 | 1.02475771 | 0.00000508 |

W starts at identity in every arm. U starts at zero; V has orthonormal columns. Both factors receive gradients after the first update. First effective W update norms: {"matrix_lr003": 0.005756096914410591, "lowrank8": 0.001174757955595851, "lowrank16": 0.001661595655605197}. Equal nominal rates do not mean equal function-space steps. This tests the complete factorized parameterization, not capacity in isolation.

Executed source `9d8bacb2ec2a9bdc6cb4ab48ecf0aa8db526cb2c`. [Run](https://github.com/pvd232/rico-rebuild/actions/runs/36489192389). Cloud revision `0ea3fdb53af837fd5487ea3bc030a4b3969e02c7b87889848221ab515a9e5167`. All 60 checkpoints replayed; maximum error 0.0. All 322 cloud files verified. The full-matrix control reproduces the locked recipe at every saved endpoint.

- [Receipt](metric_lowrank_20260928/receipt.json), [decisions](metric_lowrank_20260928/decision.json), [curves](metric_lowrank_20260928/lowrank_trajectories.png).
- [Student and metric losses/gradients](metric_lowrank_20260928/student_loss_and_metric_trajectories.csv), [teacher losses](metric_lowrank_20260928/teacher_loss_trajectories.csv).
- [Protocol](direct_mil_metric_lowrank_protocol_2026-09-28.md), [implementation review](direct_mil_metric_lowrank_review_2026-09-28.md).

No ensembles or historical predictor targets. Fixed epoch and seed panel. HOLD remains adaptive development data; no independent test-population claim.

Decision: retain the locked full matrix. Both ranks have tiny mean HOLD gains with mixed paired outcomes and slightly lower mean TUNE; neither meets the declared confirmation gate. No third-teacher run was launched. The smaller metrics remain a possible compression tradeoff, but this screen does not establish an accuracy upgrade. Rank-specific effective-step calibration was not tested.
