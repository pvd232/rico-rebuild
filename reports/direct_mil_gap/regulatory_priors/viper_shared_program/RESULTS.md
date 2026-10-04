# Shared-program VIPER refactor

> **Current revision awaits review.** The tensor-level objective correction is CPU-tested only. Full VIPER verification has not been rerun, as requested. The verified execution and scores below belong to source `184f29d8a27e9fdfc5f03d58eb10769133555b42`, before this correction. See [OBJECTIVE_REVIEW.md](OBJECTIVE_REVIEW.md).

The refactor preserves the accepted model's scientific behavior while replacing the experiment-runner adapter with explicit stage and domain APIs. Execution source: `184f29d8a27e9fdfc5f03d58eb10769133555b42`. Run: `01M3YP3TP3PQZG6934APXA64BY`, experiment `rico_shared_program_external_v3`.

## Metric and stage changes

`pearson_delta` now calls the existing `rico.eval.metrics.pearson_delta_torch`, using float64 CPU tensors, the canonical denominator clamp, and finite-row filtering. There are no split-specific Pearson metric IDs. TUNE and HOLD describe data membership.

VIPER fixes metric recording/recomputation mode and dependency roles in its experiment-wide registry. Accordingly, the live training objective is the actual five-component `shared_program_objective`; TUNE checkpoint selection uses the same canonical Pearson function and saves its history and selected predictions. HOLD Pearson delta is independently recomputed from the declared prediction artifact. Validation data is never relabeled as benchmark data to bypass that contract.

The active stages are `publish_evaluation_data`, `train_shared_program`, and `evaluate_response`. The `frozen128_*` stage/metric modules, experimental runtime adapter, and old preparation command are removed. Domain code takes explicit data and configuration; it imports no experiment drivers and uses no initializer bypasses, monkey patches, or import-path mutations. Runtime inputs and checkpoints load with `weights_only=True`. The offline migration tool is the explicit compatibility boundary for the prior hash-verified prepared package.

## Independent VIPER confirmation

VIPER status: **verified**. Candidate attempt 1 and independent confirmation attempt 2 both selected pass 8 and returned **0.621907412819066** on HOLD. The accepted model and prediction artifacts are byte-identical across the two attempts; both artifact comparisons and exact metric comparison passed. The model state also matches the preceding implementation exactly, as documented below.

`benchmark_result.yaml` contains the immutable candidate/confirmation snapshot references. Separate stage receipts, metric recomputation receipts and training histories are retained alongside it. Six contract/regression checks passed; `integration_checks.json` records their execution.

## Exact parity with the preceding implementation

Fresh seed-123460 training ran 25 initial teacher epochs and eight alternating predictor/teacher passes. The comparison in `fresh_parity.json` establishes:

- Identical initialization, all 33 teacher-epoch loss records, all eight predictor-pass loss records, and all batch/hiding streams.
- Bit-identical final model state, response basis, Family64, donor memory and teacher keys.
- Bit-identical HOLD predictions and targets; maximum prediction difference **0.0**.
- No `rico.experiments` modules imported by the new verification path.
- Pass **8** selected in both implementations.

| Quantity | Canonical torch Pearson delta |
| --- | ---: |
| TUNE, selected pass 8 | 0.6620431622028652 |
| HOLD, accepted checkpoint | 0.621907412819066 |

The preceding reported HOLD value, 0.6219074188586312, used a different native-dtype/+epsilon calculation. Its difference from the canonical score is **6.04e-9**, with unchanged predictions. The historical five-seed mean, 0.6208171248624657, remains evidence under its original reporting formula; it has not been silently relabeled as a new torch-metric measurement.

Accepted model state SHA-256: `25e3814c9b215f7d1c4c8136604d34af75f2c8e0f38a6c3c2a3306ef87afc145`.

New model file SHA-256: `2bbbf25d2939bf72dfc6c2ba0669fd2e7b43415feac85b39e3ef4146feb7748b`. Serialization/schema changed, so this file hash differs from the old checkpoint even though every model tensor is identical.

## Integration corrections retained as evidence

The initial plan was rejected before training because live and recomputed specifications conflicted under one metric ID. The corrected declaration distinguishes the optimized composite loss from Pearson checkpoint selection and benchmark scoring.

The next validation attempt exposed a real target-boundary error: FIT loss targets were float32, while FIT reference targets were float64 and differed by up to 1.1920928955078125e-7. Substituting the reference targets caused small training drift. That run was stopped before confirmation and is not accepted evidence. The schema now preserves both original arrays separately. A regression test protects this distinction, and exact full-trajectory parity passed after the fix. The superseded attempt receipt is retained.

## GPU shutdown

The L4 instance `mantra-rico-l4` in `us-east1-d` is **TERMINATED**. Cloud shutdown time: 2026-10-02 16:31:00 UTC. The cloud-state receipt is `power_state.json`.

## Scope

Prepared FIT-derived inputs, biological priors, basis-dependent representations, control estimates and cell pool remain external. Teacher and predictor weights are freshly initialized. This verifies the declared training recipe, not a rebuild of every upstream asset from primary raw sources. HOLD remains a previously used development set. Mid-training interruption/restoration was not exercised; structured resume-state validation is part of the VIPER run.
