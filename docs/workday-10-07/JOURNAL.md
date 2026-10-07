# Overnight checklist: turnkey model CLI

Status: integration implemented under the user's revised scope: connect existing
components and use lightweight smoke checks, without retraining. The executable
recipe is [TURNKEY_MODEL_CLI.md](../TURNKEY_MODEL_CLI.md). The checklist below
records the original, broader plan; unchecked numerical execution tasks are
outside the original integration acceptance test.

Implemented: control-builder wiring, STRING parser integration, automatic native
reference handoffs, resumable orchestration, optional training, separate
checkpoint prediction and CPU evaluation. Fixture tests exercise the command
connections. The CPU smoke check loads all four selected checkpoints and
reproduces their saved HOLD scores. Full reports are retained under
[archive/quality/turnkey-cli-20261007](../../archive/quality/turnkey-cli-20261007/).

At the user's subsequent request, a fresh MIL teacher and predictor were trained
on an L4 using the frozen prepared inputs. Acquisition, training and evaluation
took 465.82 seconds. TUNE was 0.6628920542935494 and HOLD was
0.6245667841450133; seven passes completed and pass six was selected.
Separate checkpoint inference matched the native evaluation predictions exactly
after correcting CUDA workspace setup to precede input loading. CPU scoring
reproduced the HOLD result. See
[results](../../experiments/fresh_training_20261007/results.json) and the
[source checks](../../archive/quality/mil-full-training-20261007/summary.json).
A subsequent fresh Hopfield check trained seeds 123457–123459 from the current
prepared inputs in `us-west1-a`. Training and separate TUNE/HOLD inference plus
CPU evaluation took 82.39 seconds, excluding provisioning and input transfer.
Mean HOLD was 0.6048336942166479. All six separate prediction arrays matched
training evaluation exactly. See the
[Hopfield results](../../experiments/hopfield_training_20261007/results.json) and
[source checks](../../archive/quality/hopfield-training-20261007/REVIEW.md).
The subsequent [native Hopfield certification](../HOPFIELD_CERTIFICATION.md)
independently confirmed all three seeds and reproduced the fresh checks'
prediction arrays exactly. Those confirmed checkpoints now supply the current
model and benchmark pointers. MIL retains its independently confirmed native
checkpoint, whose bytes fresh training reproduced exactly. Original-source
reconstruction and control-bank refitting through the orchestration command
remain unexercised; the certification reused the completed representation fits.

The outcome is one command that obtains the original source downloads, builds
the shared inputs, trains MIL and Hopfield, selects checkpoints on TUNE, and
saves HOLD predictions and scores. Separate commands must reload a checkpoint
for inference and evaluate saved predictions.

## Implemented interface

The implementation follows the existing `rico.commands` convention. Training
is opt-in; the commands below request it explicitly.

```bash
python -m rico.commands.model_pipeline run \
  --model both \
  --run-id full_rebuild \
  --train --refit-control-programs

python -m rico.commands.model_pipeline predict \
  --run /absolute/path/to/records/mil_123464_inference.json \
  --split hold --output /absolute/path/to/predictions.npz

python -m rico.commands.model_pipeline evaluate \
  --predictions /absolute/path/to/predictions.npz \
  --truth /absolute/path/to/benchmark_truth.npz
```

`--model` accepts `mil`, `hopfield`, or `both`. Input reconstruction is the
default; `--train` additionally fits model weights. Verified, unchanged upstream
artifacts
can be reused; an explicit `--refit-control-programs` option requests a new bank
fit. A fresh training run initializes new model weights. An explicit resume
option preserves completed measurements and continues an interrupted run.

## Existing work to reuse

- The control programs have already been fitted. Their bank and metadata are
  referenced by [response_source_artifacts.json](../../configs/inputs/response_source_artifacts.json).
  Connecting fresh fitting to the command requires input and output wiring.
- [control_programs.py](../../src/rico/domain/control_programs.py) owns
  `build_control_residuals`, `write_control_residuals`,
  `build_control_program_bank`, and `write_control_program_bank`.
- [rebuild_source_foundation.py](../../src/rico/commands/rebuild_source_foundation.py)
  and [rebuild_response_sources.py](../../src/rico/commands/rebuild_response_sources.py)
  already execute source preparation and response reconstruction. The response
  command currently imports the saved bank references.
- [run_string_interactions.py](../../tools/run_string_interactions.py) already
  implements the adopted STRING mapping and graph construction. Its executable
  entry point runs three ablations; the production CLI must call reusable
  implementation code and execute only the selected variant.
- Native training is implemented by
  [publish_mil_benchmark.py](../../src/rico/commands/publish_mil_benchmark.py) and
  [publish_hopfield_benchmark.py](../../src/rico/commands/publish_hopfield_benchmark.py).
  Checkpoint reload and prediction already exist in the model inference code.

## Model choices to preserve

- [ ] Bind the current settings from [direct_mil.json](../../models/direct_mil.json)
  and [asymmetric_hopfield.json](../../models/asymmetric_hopfield.json), including
  MIL seed `123464` and Hopfield seeds `123457`, `123458`, and `123459`.
- [ ] Preserve the ordered 1,703 FIT / 82 TUNE / 272 HOLD partition and the
  official 5,000-gene response axis.
- [ ] Use all original treated cells for the included perturbations and OT
  anchoring, against the existing 10,576 QC-selected controls.
- [ ] Keep main Family64 and the dedicated control Family64 separate. Fit the
  latter to the shared all-treated response target and preserve its separate
  annotation, physical-interaction and CORUM inputs.
- [ ] Preserve MIL control conditioning and zero added expression correction.
  Hopfield retains its zero expression shift and response-only donor memory.
- [ ] Use STRING functional combined-score associations at 112 coordinates for
  MIL interaction identity. Preserve the control predictor's physical PPI input.
- [ ] Exclude Joung. Keep HOLD outcomes outside fitted inputs and use TUNE for
  checkpoint and retrieval-policy selection.

## 1. Establish the execution environment and source inputs

- [ ] Inspect the local and GPU checkouts, Git revisions and unrelated changes.
  Commit only this work in coherent increments on the requested branch.
- [ ] Verify the project environment, declared Viper revision, CUDA availability
  and recorded runtime in the
  [MIL certification](../../experiments/mil_string112_certification_20261006/runtime.json).
- [ ] Check cloud credentials, source accessibility, available disk space and
  download sizes before allocating numerical work. Keep credentials out of
  configuration, logs and saved references.
- [ ] Consolidate the current source definitions into one configuration consumed
  by the command. Include Atlas, GEARS, HGNC, UniProt, STRING, control PPI/CORUM,
  GenePT, DepMap, process and regulatory sources with pinned versions and hashes.
- [ ] Distinguish downloaded GenePT/AlphaGenome outputs from their RICO
  transformations. Regenerating the upstream external models is outside scope.
- [ ] Remove dependencies on absolute paths inside previous VM workspaces and
  temporary `.viper/workspaces` input copies. Resolve original inputs through
  native download or saved artifact references.

Done when the command can validate every required source and prerequisite before
starting a fit, and identifies each unavailable source by name.

## 2. Connect the existing control-program builders

- [ ] Add native residualization and program-bank stages around the existing
  numerical functions, with declared configuration and persisted outputs.
- [ ] Supply the slim Atlas, control-program panel, residual metadata and bank
  configuration from the source-foundation outputs and accepted fit settings.
- [ ] Save residual arrays and metadata before fitting. Save the bank and its
  metadata immediately after fitting, under their producing run.
- [ ] Feed the bank outputs into the existing response plan for control-state
  projection and OT. Keep the saved-bank route available for verified reuse.
- [ ] Make a fresh bank fit construct its inputs from source-foundation outputs.
  Record the selected saved bank or fresh fit in the run.
- [ ] Test both fresh-build and saved-bank paths, including gene/cell ordering,
  mismatched metadata rejection and reuse after a downstream failure.

Done when both paths supply the same required bank interfaces to response
reconstruction. The reuse path consumes the completed numerical fit.

## 3. Integrate current STRING112 and control settings

- [ ] Move the reusable STRING parser into the prior implementation package and
  have the ablation tool call that owner. Update active callers and remove the
  displaced implementation.
- [ ] Declare downloads for the pinned human STRING v12 aliases and functional
  combined-score links. Retain expected file hashes and sizes.
- [ ] Preserve score >=700, weights equal to score/1000, unambiguous gene mapping,
  maximum-confidence duplicate edges, undirected edges and removal of self edges.
- [ ] Persist the mapped graph, mapping exclusions and FIT/TUNE/HOLD coverage.
  Apply the existing interaction preprocessing and FIT-only 112-coordinate fit.
- [ ] Update interaction reconstruction to consume this graph explicitly;
  remove the active default that silently selects the provider union.
- [ ] Bind `rebuild_control`'s `zero` output as final `control_components` while
  retaining the dedicated control predictor and its conditioning outputs.
- [ ] Test STRING substitution, FIT-only fitting, current target alignment and
  zero shifts. Assert that the control PPI/CORUM blocks remain separate.

Done when the standard reconstruction path assembles the adopted model inputs
through production stages with the selected defaults.

Commit boundary: control-program and STRING integration, with focused tests and
the required Python checks passing for active code.

## 4. Connect every reconstruction output automatically

- [ ] Add the proposed `model_pipeline` command using the existing Viper APIs
  and numerical owners. Keep imports at module scope.
- [ ] Execute foundation -> control programs -> response populations/OT/geometry
  -> main Family64 -> dedicated control predictor -> response dictionary.
- [ ] Build MIL-specific GenePT, STRING112, DepMap, process and regulatory
  representations from the same catalogue and partition.
- [ ] Generate each downstream input manifest from the returned named artifact
  references. Reuse `RunArtifactDraft` and the existing input schemas.
- [ ] Assemble MIL's 15 upstream inputs and Hopfield's shared inputs; emit the
  final native `model_inputs.json` for each model automatically.
- [ ] Keep benchmark split and truth references separate from fitted inputs.
  Check gene order, perturbation order, shapes and source identities at joins.
- [ ] Use the caller's run ID throughout. Parameterize helpers that currently
  hardcode experiment names, so concurrent or repeated runs remain distinct.
- [ ] Share upstream fits between models. Preserve completed stage outputs and
  resume only missing, failed or changed stages. Require explicit resumption
  when a requested run already exists.
- [ ] Run fresh MIL and all three Hopfield seeds with the current training
  configurations. Save checkpoints, TUNE selection history and HOLD predictions.
- [ ] Write one final result index linking source configuration, prepared input
  manifests, runtime, model checkpoints, predictions, scores and run records.
- [ ] Default to one candidate execution. Make independent confirmation an
  explicit option because it repeats the model pipeline.

Done when one invocation generates every intermediate manifest and records each
input's producing run or download.

## 5. Expose checkpoint inference and saved-prediction evaluation

- [ ] Implement `predict` using MIL's existing model construction and
  `predict_split`, and Hopfield's checkpoint loader and retrieval implementation.
- [ ] Resolve each checkpoint's required prepared data from its run index.
  Preserve MIL manifest/hash checks and Hopfield donor/query checkpoint checks.
- [ ] Save predictions with perturbation IDs, response-gene IDs, split and model
  identity. Restrict inference reads to checkpoint and prepared query/donor inputs.
- [ ] Implement `evaluate` using `pearson_delta_torch(..., device="cpu")`.
  Check perturbation and gene axes before reading matching truth values.
- [ ] Test checkpoint reload versus saved training-evaluation predictions, and
  test evaluation using saved arrays on CPU.
- [ ] Document that prediction covers queries represented by the prepared
  inputs. Adding arbitrary new genes requires their prior and graph inputs.

Done when a separate process can load each new checkpoint, predict, then score
the saved predictions directly.

Commit boundary: end-to-end orchestration and prediction/evaluation commands,
with integration tests and required Python checks.

## 6. Validate the command and document the recipe

- [ ] Add fixture-based command tests for argument validation, named input
  wiring, missing sources, failed-stage resumption and separate scoring truth.
- [ ] Extend the closest existing tests: `test_source_foundation.py`,
  `test_response_sources.py`, `test_control_family.py`,
  `test_string_interactions.py`, `test_mil_interaction_identity.py`,
  `test_model_input_sources.py`, `test_mil_certification.py`,
  `test_hopfield_publication.py`, `test_model_parity.py`, and `test_eval_metrics.py`.
  Add direct numerical-owner tests for behavior outside these files' coverage.
- [ ] Before tests or remote execution, run Ruff import fixes and formatting at
  the actual target paths. Then run Pyright, affected tests, and non-mutating
  Ruff format/lint checks in the required order.
- [ ] Run repository-wide Ruff and Pyrefly for active Python files, then archived
  scripts separately. Retain complete file lists, full reports, exit codes and
  finding counts. Repair introduced regressions and identify existing findings.
- [ ] After the source checks pass and overnight execution is authorized, run
  the original-source command in an isolated run using only declared sources
  and artifact references. Measure the fresh control fit early; numerical runtime remains
  unmeasured until then.
- [ ] Compare rebuilt inputs with the frozen inputs: named axes, populations,
  shapes, preprocessing choices and tensor values. Report exact matches and
  bounded numerical differences separately; retain comparison outputs.
- [ ] Complete fresh training, separate checkpoint inference and CPU evaluation
  for both models. Persist each successful measurement before subsequent work.
  Repair orchestration/reporting failures by reusing those outputs.
- [ ] Record scores and differences from the existing baseline. Keep the current
  model pointers, benchmark index and immutable historical receipts unchanged.
- [ ] Update the README, model pipeline guide and input inventory with tested
  commands, runtime prerequisites, storage locations and expected outputs.
- [ ] Commit and push the task changes; verify the upstream commit. Preserve
  unrelated changes, including the current `.vscode/settings.json` edit.
- [ ] Release GPUs allocated for the overnight work when numerical work ends.
  Record instance state, completed stages, blockers and the next exact command.

Done when a clean checkout can run the documented source-to-score command, reload
both models for inference and evaluate their saved outputs. Record precisely
which fresh executions passed, separately from fixture-test results.

Commit boundary: tested documentation, final checks and run summaries.

## Overnight budget and stopping rule

The planning allowance is six hours for integration and checks; numerical
rebuild/training time is additional and must be measured. The user subsequently
authorized a smaller integration and smoke-test task; this original budget does
not describe work performed.

| Budget | Work | Deliverable |
|---|---|---|
| 30 minutes | Environment and source audit | Runnable prerequisites and current source configuration. |
| 75 minutes | Control-program and STRING integration | Native builders feeding the adopted response/prior paths. |
| 90 minutes | Reconstruction orchestration | Automatic manifests and one source-to-training command. |
| 45 minutes | Inference and evaluation | Separate checkpoint prediction and CPU scoring commands. |
| 60 minutes | Tests and Python checks | Recorded results for each affected boundary. |
| 15 minutes | Documentation and handoff | Tested recipe and exact unfinished work, if any. |
| 45 minutes | Reserved slack | Debugging and integration overruns. |

If automatic input assembly is still incomplete at the midpoint, finish that
dependency before starting full numerical execution. Defer optional cloud
publication and independent confirmation; report an incomplete end-to-end test
explicitly. Preserve each successful numerical output across repairs.

Scope excludes architecture changes, new ablations, retraining external source
models, changing the frozen SOTA pointers, broad legacy cleanup and new Viper
protocol machinery. Reproducible temporary files created by this work should be
removed under the existing cleanup rules.

## Shutdown handoff to fill during execution

- [ ] Record the implementation commit and validation-report locations.
- [ ] Link completed reconstruction, training, inference and evaluation outputs.
- [ ] State whether the fresh source-to-score acceptance run passed.
- [ ] List any blocker and its failing command, then the first command to resume.
- [ ] Confirm the final GPU state.
