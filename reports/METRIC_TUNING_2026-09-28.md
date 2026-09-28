# Learned metric tuning: penalty, matrix rate and temperature

Nine single-factor settings on the current fresh recipe, with two newly trained teachers crossed with two freshly initialized students. Fixed response64 cell bags; full 128D fading teacher anchor; random 20% donor withholding; exact reconstruction ridge 0.01 and weight 0.1. No ensembles or historical predictor supervision. Primary student epoch 32; epoch 16 is secondary.

| Setting | Mean HOLD | HOLD change | Mean TUNE | HOLD wins | TUNE wins | Confirmation gate |
|---|---:|---:|---:|---:|---:|---|
| reference | 0.578820268 | — | 0.349031835 | — | — | — |
| penalty0 | 0.578539320 | -0.000280947 | 0.348819201 | 0/4 | 0/4 | False |
| penalty001 | 0.578578204 | -0.000242064 | 0.348851143 | 0/4 | 0/4 | False |
| penalty003 | 0.578647661 | -0.000172607 | 0.348906391 | 0/4 | 0/4 | False |
| penalty03 | 0.579017977 | +0.000197710 | 0.349136985 | 4/4 | 4/4 | False |
| matrix_lr003 | 0.579263033 | +0.000442766 | 0.349140678 | 4/4 | 4/4 | True |
| matrix_lr03 | 0.578235334 | -0.000584934 | 0.348740097 | 0/4 | 0/4 | False |
| temperature_fixed | 0.578858263 | +0.000037995 | 0.348970460 | 4/4 | 0/4 | False |
| temperature_slow | 0.578855100 | +0.000034832 | 0.348977090 | 4/4 | 0/4 | False |

Gate: mean HOLD gain >= 0.0002, at least 3/4 paired wins, and worst HOLD no more than 0.0001 below reference. Qualifying settings: matrix_lr003. No automatic recipe adoption.

## Metric diagnostics at epoch 32

| Setting | Temperature | Min singular value | Max singular value | Penalty/response W-gradient norm | Gradient cosine | FIT effective donors |
|---|---:|---:|---:|---:|---:|---:|
| reference | 0.113695 | 0.830684 | 1.241993 | 0.289070 | -0.529431 | 276.987526 |
| penalty0 | 0.113699 | 0.761506 | 1.329186 | 0.000000 | undefined (zero gradient) | 272.021767 |
| penalty001 | 0.113698 | 0.769255 | 1.317920 | 0.042545 | -0.468590 | 272.635117 |
| penalty003 | 0.113698 | 0.784284 | 1.297337 | 0.116037 | -0.483998 | 273.778572 |
| penalty03 | 0.113692 | 0.910944 | 1.160097 | 0.487123 | -0.608164 | 281.740112 |
| matrix_lr003 | 0.113696 | 0.928072 | 1.101312 | 0.096600 | -0.506715 | 281.213806 |
| matrix_lr03 | 0.113686 | 0.719788 | 1.329418 | 0.486785 | -0.541304 | 277.274376 |
| temperature_fixed | 0.115000 | 0.829850 | 1.242494 | 0.290332 | -0.533442 | 284.243408 |
| temperature_slow | 0.114868 | 0.829934 | 1.242443 | 0.290206 | -0.533040 | 283.506195 |

The metric probe uses actual masked FIT retrieval on a fixed set of 128 queries; geometry gradient includes the declared lambda. Cosines with zero penalty gradient are undefined. Donor counts here use the complete FIT leave-one-out path. These are FIT-local diagnostics, not OOS accuracy measures. The fit_reference_loss recorded with checkpoint metrics always uses the common lambda 0.1 reference; actual lambda-specific losses are in the logs.

## Paired epoch 32 comparisons

| Setting | Teacher | Student | HOLD | HOLD change | TUNE change |
|---|---|---|---:|---:|---:|
| reference | 123460 | 123460 | 0.579120057 | +0.000000000 | +0.000000000 |
| reference | 123460 | 123461 | 0.579252267 | +0.000000000 | +0.000000000 |
| reference | 123461 | 123460 | 0.578524016 | +0.000000000 | +0.000000000 |
| reference | 123461 | 123461 | 0.578384730 | +0.000000000 | +0.000000000 |
| penalty0 | 123460 | 123460 | 0.578848131 | -0.000271927 | -0.000279441 |
| penalty0 | 123460 | 123461 | 0.579002896 | -0.000249372 | -0.000238798 |
| penalty0 | 123461 | 123460 | 0.578205318 | -0.000318699 | -0.000164764 |
| penalty0 | 123461 | 123461 | 0.578100937 | -0.000283792 | -0.000167534 |
| penalty001 | 123460 | 123460 | 0.578886665 | -0.000233393 | -0.000239899 |
| penalty001 | 123460 | 123461 | 0.579039414 | -0.000212853 | -0.000202505 |
| penalty001 | 123461 | 123460 | 0.578247504 | -0.000276512 | -0.000139522 |
| penalty001 | 123461 | 123461 | 0.578139231 | -0.000245499 | -0.000140842 |
| penalty003 | 123460 | 123460 | 0.578954978 | -0.000165079 | -0.000170034 |
| penalty003 | 123460 | 123461 | 0.579103301 | -0.000148966 | -0.000139974 |
| penalty003 | 123461 | 123460 | 0.578324151 | -0.000199865 | -0.000096181 |
| penalty003 | 123461 | 123461 | 0.578208212 | -0.000176517 | -0.000095588 |
| penalty03 | 123460 | 123460 | 0.579289187 | +0.000169129 | +0.000188082 |
| penalty03 | 123460 | 123461 | 0.579388931 | +0.000136663 | +0.000107770 |
| penalty03 | 123461 | 123460 | 0.578780967 | +0.000256951 | +0.000075986 |
| penalty03 | 123461 | 123461 | 0.578612824 | +0.000228095 | +0.000048761 |
| matrix_lr003 | 123460 | 123460 | 0.579472950 | +0.000352892 | +0.000242925 |
| matrix_lr003 | 123460 | 123461 | 0.579555326 | +0.000303059 | +0.000063419 |
| matrix_lr003 | 123461 | 123460 | 0.579063726 | +0.000539709 | +0.000123451 |
| matrix_lr003 | 123461 | 123461 | 0.578960131 | +0.000575401 | +0.000005575 |
| matrix_lr03 | 123460 | 123460 | 0.578693820 | -0.000426238 | -0.000439460 |
| matrix_lr03 | 123460 | 123461 | 0.578834683 | -0.000417585 | -0.000180964 |
| matrix_lr03 | 123461 | 123460 | 0.577818252 | -0.000705765 | -0.000378466 |
| matrix_lr03 | 123461 | 123461 | 0.577594582 | -0.000790148 | -0.000168061 |
| temperature_fixed | 123460 | 123460 | 0.579153371 | +0.000033313 | -0.000049546 |
| temperature_fixed | 123460 | 123461 | 0.579273886 | +0.000021619 | -0.000082260 |
| temperature_fixed | 123461 | 123460 | 0.578581869 | +0.000057852 | -0.000037134 |
| temperature_fixed | 123461 | 123461 | 0.578423925 | +0.000039195 | -0.000076560 |
| temperature_slow | 123460 | 123460 | 0.579150648 | +0.000030590 | -0.000044103 |
| temperature_slow | 123460 | 123461 | 0.579272383 | +0.000020116 | -0.000073528 |
| temperature_slow | 123461 | 123460 | 0.578576709 | +0.000052692 | -0.000032926 |
| temperature_slow | 123461 | 123461 | 0.578420659 | +0.000035929 | -0.000068423 |

## Verification and receipt

Completion/replay source `10cb93d2243b01a015b4ad7dbb0551ba9353da03`. [GitHub run](https://github.com/pvd232/rico-rebuild/actions/runs/36485176161). Cloud revision `908651d3a3c43b6754d38d6d7960ebd9ba67f946197af3863edf7af58961f810`.
The initial run at source 88ef381a002af36f74a6595e663f4d8d0bd91548 stopped after boot-disk exhaustion. Recovery preserved 98 checkpoints and 19 completed trajectories; only the interrupted and remaining arms continued. Eight reference epochs replayed with identical model and AdamW states before recovery. Original and recovery sources are pinned in recovery_provenance.json.
All 180 saved checkpoints replayed, including metric diagnostics; maximum error 0.0. All 857 cloud files individually verified. Reference optimizer split and loss matched exactly; full reference curves reproduced the preceding recipe on the new runner.

- [Receipt](metric_tuning_20260928/receipt.json), [paired decisions](metric_tuning_20260928/decision.json), [settings and protocol](direct_mil_metric_tuning_protocol_2026-09-28.md), [implementation review](direct_mil_metric_tuning_review_2026-09-28.md).
- [All student loss and metric trajectories](metric_tuning_20260928/student_loss_and_metric_trajectories.csv), [mean trajectories](metric_tuning_20260928/mean_loss_and_metric_trajectories.csv), [teacher losses](metric_tuning_20260928/teacher_loss_trajectories.csv).
- [Paired HOLD figure](metric_tuning_20260928/paired_hold_changes.png), [metric geometry and gradients](metric_tuning_20260928/metric_geometry_and_gradients.png), [losses and temperature](metric_tuning_20260928/loss_and_temperature_trajectories.png).

HOLD is adaptive development data. Four seed pairs are not four independent teachers or an untouched test set. No per-arm best checkpoint or best seed was selected. Fixed bags remain the baseline; the separate resampling experiment improved half-bag stability while lowering HOLD by 0.000595 on average.
