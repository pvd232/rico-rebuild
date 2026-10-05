# Model parity

Both models preserve their numerical behavior after the cleanup. Published
checkpoints reproduce every TUNE and HOLD prediction exactly. Complete training
runs reproduce selected weights, final model and optimizer states, losses,
selection histories, and predictions exactly.

| Model | Seed | TUNE Pearson delta | HOLD Pearson delta | Maximum prediction difference |
|---|---:|---:|---:|---:|
| MIL | 123464 | 0.6643030114567651 | 0.6230215662130288 | 0 |
| Hopfield | 123457 | 0.6388242346972626 | 0.5969482481479693 | 0 |

TUNE contains 82 perturbations and HOLD contains 272; each prediction has 5,000
genes. Target values, perturbation identities, and gene order also match.

Hopfield completed 180 updates and selected epoch 40. MIL trained its initial
teacher for 25 epochs, completed eight predictor passes, and selected pass six.
MIL's batch streams and complete teacher history match. Fresh training also
reproduces the published models' selected and final numerical states.

The earlier MIL records contain an unused `gene_supervision: null` field that the
cleanup removed. The [raw comparison](runs/comparison/01M44P00000000000000000007/artifacts/compare_mil/report/report.json)
retains that schema difference. The [numerical comparison](runs/comparison/01M44P00000000000000000007/artifacts/compare_mil/report/numerics.json)
checks all 869 final-state tensors and excludes only that confirmed null field.
Elapsed pass times are excluded from history comparison.

The comparison uses source `7b55175c` from before the objective and model cleanup,
and source `6d92bfc6` after the MIL metric-module rename. The measured model source
and configurations [match current main](source-continuity.json). Native training
and evaluation stages ran on the same L4 GPU and runtime. Viper metric sinks
recorded training losses; ViperCloud stored and verified the retained artifacts.

The [verification](runs/comparison/01M44P00000000000000000007/verification.json)
contains numerical comparisons and run identities. Each measurement run retains
its source/input hashes, configuration, runtime, metric records, output hashes,
and `cloud-files.json` with references to the saved arrays and training states.
The [Hopfield calibration record](calibration-projection.json) records removal of
three zero-weight fields from the historical calibration input; the two active
weights retain their original values.

[Source validation](../../archive/quality/model-parity-states-20261004/checks.json):
208 tests passed, one skipped; Pyright, active Ruff, and active Pyrefly passed.
The [separate archived scans](../../archive/quality/model-parity-states-20261004/validation/summary.json)
still fail with 629 Ruff and 527 Pyrefly findings across 45 historical files.
