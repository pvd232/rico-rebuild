# Hopfield objective review — 2026-10-04

Reviewed `src/rico/domain/hopfield/asymmetric/objectives.py` and updated its
calibration, training, preparation, and registered-metric callers on main.

The active objective is donor-distribution KL plus matched-response MSE. Its
losses and gradients agree with independent equations in float32 and float64
for seeds 123457–123459. A CPU calibration and one-update training test reproduces
the previous optimizer update exactly. The coordinate teacher is byte-identical
for both supported dtypes. No published GPU checkpoint was replayed in this review.

Removed unused coefficient and correlation losses, TUNE loss evaluation,
row weighting, returned diagnostic tensors, and the training objective's
prediction-policy dependency. Explicit FIT tensors replace the untyped bundle
interface. Shape checks reject silent target broadcasting. Teacher distributions,
temperatures, fixed response tensors, and positive finite coefficients are checked.
Old five-field calibration records are rejected; new calibration produces two
fields. Historical records and checkpoints were not edited.

## Validation

- Pyright: six changed Python files, exit 0, zero diagnostics (`pyright.final.json`).
- Focused objective and active-plan tests: exit 0, 39 passed (`tests.final.txt`).
- Ruff formatting, configured lint, and docstring checks: exit 0.
- Schema field descriptions: checked by the objective regression tests.

Full scans include all Git-owned Python files, including untracked task tests.
Files with an `archive` path component form the separate historical scope.
Each directory contains complete file manifests, JSON diagnostics, stderr, and
commands with exit codes. Active scans ran before archived scans. Large JSON
diagnostics are gzip-compressed; decompression restores the complete original report.

| Scope / checker | Before | After | Exit after |
|---|---:|---:|---:|
| Active Ruff | 3,643 | 3,595 | 1 |
| Active Pyrefly | 2,989 | 2,946 | 1 |
| Archived Ruff | 14,133 | 14,133 | 1 |
| Archived Pyrefly | 5,873 | 5,873 | 1 |

All full scans failed on existing findings. Diagnostic comparison ignores line
movement and compares path, diagnostic code, and message, with multiplicity.
It found zero added diagnostics, 48 removed Ruff findings, and 43 removed Pyrefly
findings (`comparison.json`). The baseline contains 298 active and 420 archived
files; the final scope adds one active test file. Exclusions and severities were
unchanged. Intermediate reports retain the first repair's results. Initial
Pyright and test reports retain failures subsequently repaired. The separate
runtime-config Pyright attempt was cancelled after rejecting absolute include
paths and is not a completed check.

The full training, inference, and MIL code review remains separate from this
objective repair.
