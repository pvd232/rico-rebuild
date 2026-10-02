# Shared-program VIPER integration

This supersedes the `frozen128_*` adapters. The architecture is the selected fixed response basis of width 128 with a learned rank-32 program composition, seed 123460, 25 fresh teacher epochs and eight alternating predictor/teacher passes. The highest TUNE Pearson delta selects the checkpoint. Prepared priors, FIT-derived response dependencies, control estimates and normalized cell inputs remain external for this pass. This does not claim a rebuild from primary raw sources.

## Metric contract

There is one VIPER metric, `pearson_delta`, implemented in `rico.metrics.pearson_delta`. It calls the existing `rico.eval.metrics.pearson_delta_torch` with CPU float64 execution, clamped denominator and finite-row filtering. TUNE checkpoint selection passes prediction/target arrays to this function; isolated benchmark workers load the same arrays from the declared predictions artifact. A precomputed scalar is never accepted as a metric observation. VIPER binds recording/recomputation mode and dependency roles to the experiment-wide metric specification, so its live training objective is `shared_program_objective`, the sum of the five weighted loss components actually optimized. TUNE Pearson delta is retained in the selection history and selected prediction artifact; the benchmark registers the single recomputed `pearson_delta` metric. This avoids inventing separate metric identities or labeling validation artifacts as benchmark data.

TUNE and HOLD identify populations, not metrics. Training records identify `split=tune`; evaluation declares `ResponseEvalConfig(split='hold')` and uses a separate benchmark split-membership artifact and truth artifact. The historical native-dtype correlation formula remains only in the differentiable training objective, preserving the optimization recipe. Correcting the reporting metric can change the last decimal places without changing predictions.

## Stage and domain boundaries

- `publish_evaluation_data`: copies the external truth and publishes explicit perturbation IDs and row membership for the benchmark.
- `train_shared_program`: validates declared inputs, calls the domain trainer, records the optimized composite loss and canonical TUNE selection history, and exports model, resume state, training snapshot and report.
- `evaluate_response`: loads a tensor-only checkpoint, predicts the declared split rows, validates axes and emits predictions/targets for metric recomputation.

The model, resident teacher and training objective live in `rico.domain.shared_program`. They do not import experiment drivers, mutate import paths, patch functions or bypass constructors. The objective explicitly computes residual reconstruction, retrieval, alignment and program-decoded gene correlation. Existing domain graph/decoder implementations remain shared.

Prepared schema 2 consists only of tensors, primitive values and containers and is loaded with `weights_only=True`. `tools/migrate_shared_program_inputs.py` is an offline migration of the hash-verified existing package, not a stage or a runtime dependency. It is the only compatibility boundary that unpickles the prior trusted objects. No teacher keys or trained predictor enter training inputs. TUNE truth is separate; HOLD outcomes enter only benchmark evaluation.

Evaluation declares only model, response data, manifest, membership and truth. It does not load teacher cell pools, initial dependencies or TUNE targets. Resume state stores all three optimizer states, model and teacher weights, dependency state, RNG state and deterministic sampler position.

## Reproduction

Migrate the existing prepared package once:

```bash
PYTHONPATH=src python tools/migrate_shared_program_inputs.py \
  --source inputs/frozen128_external --destination inputs/shared_program_external
```

Run the pinned GPU environment with deterministic torch and the recorded PyG runtime:

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=/home/machina/rico-controlstate-stopping-experiment/direct_mil_identity/runtime_pyg_270:src \
/home/machina/rico/.venv/bin/python -m rico.commands.publish_shared_program_benchmark \
  --experiment-id rico_shared_program_external_v1
```

VIPER runs a fresh candidate and independently repeats its pinned plan with stage reuse disabled. The accepted model and predictions must reproduce exactly. HOLD has been used during development; the independent confirmation establishes execution reproducibility, not a new untouched test population.
