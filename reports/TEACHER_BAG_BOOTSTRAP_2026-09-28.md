# Teacher response-cell bootstrap follow-up

Triggered by strong half-bag key sensitivity in the preceding graph screen. Train fresh teacher15/student32 with new same-size bootstrap bags each teacher epoch; keep full128 fading anchor, random donor withholding20%, student alignment1, ridge0.01 and auxiliary weight0.1. No added consistency loss or historical predictor supervision. Canonical fixed bags define final teacher keys.

| Recipe | Mean HOLD | Worst HOLD | Mean TUNE |
|---|---:|---:|---:|
| Current fixed-bag recipe | 0.578820268 | 0.578384730 | 0.349031835 |
| Bootstrap teacher training | 0.578225212 | 0.577734602 | 0.349150236 |

Mean HOLD change -0.000595056, 0/4 wins. Mean TUNE change +0.000118401, 2/4 wins. Two teachers crossed with two students, not an ensemble. Fixed32 primary and16 secondary; no best-epoch selection.

Bootstrap training improves the intended stability diagnostic: half-bag key cosine rises0.6831 to0.8106 and the FIT LOO correlation drop falls0.01983 to0.00985. Yet fixed32 HOLD decreases in all four seed pairs, with mean loss0.000595056; the fixed16 comparisons also lose all four pairs. Full-bag FIT retrieval correlation declines0.73786 to0.73337. This demonstrates a stability/performance tradeoff for this intervention, not that all sampling stabilization must fail. The design also changes access to the full FIT cell pool, so the loss cannot be assigned solely to bootstrap noise. Do not adopt it or add a stronger consistency loss on the strength of this result. Keep the existing fixed-bag recipe. No third-teacher extension is warranted by these outcomes.

| Teacher | Student | HOLD | HOLD change | TUNE | TUNE change |
|---|---|---:|---:|---:|---:|
| 123460 | 123460 | 0.578659628 | -0.000460430 | 0.348536235 | -0.000141443 |
| 123460 | 123461 | 0.578683933 | -0.000568334 | 0.349718348 | -0.000301217 |
| 123461 | 123460 | 0.577822685 | -0.000701331 | 0.348343087 | +0.000667528 |
| 123461 | 123461 | 0.577734602 | -0.000650127 | 0.350003273 | +0.000248734 |

## Sampling sensitivity

| Training bags | Half-bag key cosine | Median split-key distance | Distance / nearest-other | Full FIT LOO corr | Half-bag FIT LOO corr | Corr drop | Donor KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed | 0.683148 | 0.285642 | 1.047638 | 0.737863 | 0.718034 | 0.019828 | 0.128586 |
| bootstrap | 0.810582 | 0.159074 | 0.770234 | 0.733369 | 0.723515 | 0.009854 | 0.064652 |

These are FIT diagnostics on the same canonical selected-cell bags and splits. Half-bag stress does not directly estimate full-bag deployment error.

## Data and scope

The source pool has 197151 FIT cells, versus 169637 canonical selected cells, for 1427 perturbations. Canonical selected-cell reprojection maximum error is 7.152557373046875e-06. Original cell-count quantiles min/p10/median/p90/max: [5.0, 46.0, 116.0, 244.0, 1965.0]. Source residuals and labels are hash-verified. Exact per-epoch source-row draws are saved in cloud artifacts.

With-replacement sampling keeps the original bag count, including perturbations with fewer than192 cells. The experiment changes stochastic sampling and, where available, exposure to additional FIT cells together; it does not isolate their individual contributions. Teacher bank refresh uses the same sampled bags as live training each epoch. Final bank and student/inference inputs use canonical bags. Targets, preprocessing basis, identity features and decoder remain fixed.

## Receipt

- [Run](https://github.com/pvd232/rico-rebuild/actions/runs/36409205868); executed source `8be725cf625916e267f1b2d0a2578670769a45b8`.
- Cloud revision `e35c6629a9b511c12321396b78567f0c0070af73a12b03ba659ac69f862a5fbd`.
- 20 checkpoints replayed, maximum error 0.0; 175 verified cloud files.
- [Checkpoint receipt](teacher_bag_bootstrap_20260928/receipt.json), [sensitivity comparison](teacher_bag_bootstrap_20260928/sensitivity_comparison.json), [sampling figure](teacher_bag_bootstrap_20260928/sampling_sensitivity.png).
- [Student loss CSV](teacher_bag_bootstrap_20260928/student_loss_trajectories.csv), [teacher loss CSV](teacher_bag_bootstrap_20260928/teacher_loss_trajectories.csv), [loss figure](teacher_bag_bootstrap_20260928/loss_trajectories.png).
- [Protocol and review](direct_mil_teacher_bag_bootstrap_protocol_2026-09-28.md). HOLD remains adaptive development data.
