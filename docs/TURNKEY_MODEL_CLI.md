# Rebuild, train, predict and evaluate

VIPER reconstructs both datasets in one plan. RICO records the trained
checkpoint and the inputs required to predict each held-out perturbation.

## Production G

`predict` defaults to the registered G checkpoint. Use the [G release guide](G_RELEASE.md)
for its pinned inputs, independent replay checks and rollback. `predict --run`
selects an explicit confirmed inference index. The `run` command below reproduces
the paper study and uses its own training configuration.

## Historical checkpoint checks

The integration was tested with small fixtures and the current saved checkpoints
and predictions on CPU. A subsequent fresh MIL run used the existing frozen
prepared inputs, fitted a new teacher and predictor, and scored 0.6245667841450133
on HOLD. Separate GPU checkpoint inference matched the training-stage predictions
exactly; CPU evaluation reproduced the score. See the
[run results](../experiments/fresh_training_20261007/results.json).
A separate fresh Hopfield check trained all three seeds from the current
prepared inputs. Mean HOLD was 0.6048336942166479; separate TUNE/HOLD checkpoint
inference matched training evaluation exactly, and CPU scoring reproduced every
HOLD result. See the [Hopfield results](../experiments/hopfield_training_20261007/results.json).
Those fresh checks reused the original-source representation fits. A subsequent
native Viper run independently confirmed all three Hopfield seeds and reproduced
the fresh checks' prediction arrays exactly. These confirmed checkpoints are now
current. The October MIL release used its confirmed native checkpoint; fresh MIL
training reproduced its checkpoint bytes exactly. See the
[Hopfield certification](HOPFIELD_CERTIFICATION.md) and
[MIL certification](STRING112_CERTIFICATION.md).

## Source access

Use the locked environment with aria2c on PATH. The raw replay reads original
provider files and the archived RICO measurements using RICO_DATA_TOKEN.
Supply a short-lived Google access token through the process environment.
The identity needs storage.objects.get on the pinned objects in the
mantra-mlfg-prod-uscentral1-8e7a bucket. Keep the token out of study files.

## Choose an experiment

The run command defaults to [the paper study](../configs/studies/paper.json).
Both models selected whitened RICO control matching with ε = 1 on TUNE.
They subtract matched controls, add zero correction and use 64 coordinates
predicted from all 6,766 annotation columns. MIL uses seeds 123464–123466
and Hopfield uses 123457–123459.

The [keyword experiment](../experiments/hopfield_keywords_20261220/JOURNAL.md)
kept the KL coefficient at one and the matched expression MSE coefficient at
443.4873806627321. The paper study holds both coefficients fixed across control
representations. The calibration stage also reports what the new FIT gradients
would imply. To use that measurement, set the objective to "calibrated" and
remove "fixed_mse_weight".

For paired comparisons use `--ablation` with a fresh run ID. The command
reads the paper study and preserves both seed lists. Each row below names
one change to the reference fit.

| Model | Argument | Change |
|---|---|---|
| Both | `global` | Subtract the mean control profile from each treated cell. |
| Both | `unwhitened` | Disable whitening only for transport distances. |
| Both | `epsilon_half` | Reduce the transport entropy penalty from 1 to 0.5. |
| Hopfield | `kl_only`, `equal_gradient`, `mse_only` | Replace the fixed loss with one of the three objective comparisons. |
| Hopfield | `restricted_retrieval` | Restrict the candidate counts of FIT perturbations used to predict each query. |
| MIL | `all_cells` | Train the cell teacher on every FIT cell in each perturbation. |

Use `--model hopfield` or `--model mil` for a comparison specific to one model.
The original accession URLs identify the 33 UniProt queries. VIPER fetches
the archived TSV files using the same read credential as the control bank
and verifies each SHA-256 digest and byte count. The gene panel records
[BAMI's twelve immediate-early genes](https://github.com/pvd232/bami/blob/c75e01006ffbee2110b04f7bb823a5e0d60c15e4/config/immediate_early_genes.json)
and their source revision directly in the stage settings.

An explicit study replaces the paper study. Start with a copy of the paper
file for a paired ablation. The examples below use the underlying recipe defaults.

For a global subtraction example with recipe defaults, save the following as
`global.json` and run from the repository root.

```json
{"reconstruction": {"subtraction": "global"}}
```

```bash
.venv/bin/python -m rico.commands.model_pipeline run --run-id global_comparison --study global.json --train
```

This changes both the perturbation means and the individual FIT cell
residuals used for training. Both arms score against global-control
expression changes. The independent `correction` setting chooses the shift
added to predictions. Global subtraction requires zero correction.

| Study field | Scientific meaning |
|---|---|
| `reconstruction.transport.epsilon` | Entropy penalty for control matching. The paper uses 1.0. The recipe default is 0.5. |
| `reconstruction.geometry.family_width` | Coordinates predicted from gene annotations, either 64 or 128. |
| `reconstruction.family_penalty` | Ridge penalty on annotation coefficients. The default is 100000. |
| `reconstruction.predictor.clusters` | Number of control states predicted for each perturbed gene. |
| `reconstruction.geometry.farthest_cells` | Maximum number of cells retained per perturbation for distance-based teacher sampling. |
| `mil.predictor`, `mil.teacher`, `mil.loss` | Optimizer schedules, cell sampling and coefficients for the predictor objective. |
| `mil.proxy` | Number and temperature of neighboring FIT responses and fraction withheld from the graph during training. |
| `hopfield.keys`, `hopfield.teacher` | Response projection and target similarity distribution fitted on FIT. |
| `hopfield.candidate_counts`, `hopfield.temperature_rules` | Ordered search over the number of FIT responses and their weights. TUNE selects the first maximum. |
| `mil_seeds`, `hopfield_seeds` | Independent training runs, in order. Each MIL seed applies to the teacher and predictor. |

For a smaller Hopfield retrieval search, use this study with
`--model hopfield`. Here the temperature stays fixed while the number of
training perturbations contributing to each prediction varies.

```json
{
  "hopfield": {
    "candidate_counts": [10, 25, 50, 100],
    "temperature_rules": [["fixed_070", {"fixed": 0.07}]]
  }
}
```

Each training record under `experiments/<run-id>/records` stores the
input pointers, reference recipe path and resolved settings for its seed.
Use a distinct run ID for changed settings. Replay of a selected checkpoint
uses its recorded temperature rule. Historical Hopfield checkpoints that
only store a rule name use the original temperature table.

A training replay needs a MIL teacher with its update settings and a
Hopfield calibration with the hashes of its FIT inputs. Regenerate older
preparations by running the source pipeline with a new run ID. The
`--prepared` training route accepts a matching, fully recorded calibration.
The [historical archive](../experiments/hopfield_certification_20261007/snapshot_archive.json)
identifies the original store and runtime.

## Check the current models without training

From the repository root, use the project's Python environment:

```bash
.venv/bin/python -m rico.commands.model_pipeline smoke
```

This verifies checkpoint and prediction hashes, loads weights on CPU, checks
finite weights, and recomputes HOLD scores from saved predictions. Hopfield also
loads its encoder state strictly. MIL checks the saved schema and state tensors;
constructing its complete network requires the prepared inputs and CUDA.
This command performs no new model forward passes.

## Check training on cached control comparisons

From the checkout root, use the saved FIT tensors, gene coordinates and
validation targets from the control comparison. The paper study supplies
the training settings. The prepared directory fixes the control matching
and annotation fits. Use a fresh output directory for each check.

```bash
.venv/bin/python -m tools.check_prepared_models --model hopfield --all-seeds \
  --prepared "$WORK/sensitivity/R1_100" --targets "$WORK/M" --output experiments/dev_hop
.venv/bin/python -m tools.check_prepared_models --model mil \
  --prepared "$WORK/sensitivity/R1_100" --targets "$WORK/M" --output experiments/dev_mil
```

These commands train directly on CUDA, select on TUNE and rescore the
selected checkpoint on HOLD. They skip source downloads and VIPER benchmark
confirmation. Use the source pipeline below for an independent replay.

## Reconstruct inputs

Run numerical reconstruction on a configured Linux CUDA host with the project
environment, sufficient storage, and access to the source objects referenced in
`configs/`. Viper uses the invoking host; this command does not provision a VM.

```bash
.venv/bin/python -m rico.commands.model_pipeline run \
  --model both --run-id source_rebuild
```

VIPER freezes one reconstruction plan. It obtains the source foundation, uses the existing control-program
bank by default, and connects response reconstruction, shared gene family coordinates, the
separate control predictor, the response dictionary, MIL priors, and final
assemblies. Response reconstruction produces the HOLD split and truth once.
Both models use the same benchmark pointers. The model selector limits input
assembly and training to the requested models. Hopfield with zero correction skips the control predictor and MIL priors,
and MIL skips Hopfield dataset assembly. Both need the response dictionary.

Source definitions live in [the catalogue](../configs/priors/source_catalog.json),
[UniProt downloads](../configs/priors/uniprot_feature_sources.json), and the
original-source reference manifests in [configs/inputs](../configs/inputs/).
The [artifact registry](../src/rico/artifacts/registry.py) pins the saved control
bank and metadata by URL, size and SHA-256. Their original run completed both
files before failing during control-state projection. VIPER downloads and
verifies the pair directly. The replay computes the projection again.

The control bank describes patterns fitted to residualized control expression.
Projection estimates nonnegative coefficients from log-normalized expression
on the same genes. The two transformations differ. Atlas-wide quality control
precedes the split. FIT, TUNE and HOLD separate perturbation identities.

### Refit control programs on CUDA

Build the [Lean checker](../lean/README.md) once with
`(cd lean && lake build exactKMeans)` before adding `--refit-control-programs`.
The refit clusters the normalized candidates from all NMF restarts on the GPU.
Lean verifies the final centroids, assignments and squared error for each
start. The default replay loads the pinned bank, so it skips clustering.

The control-bank fit and the cell projection solve different problems.
After consensus, the fit holds the programs fixed while updating control
weights on the residualized expression matrix. It reuses the expression–program
products and the program Gram matrix across those updates. Projection uses
accelerated NNLS on normalized expression. It returns float32 coefficients
after float64 iterations and reports the last update and the KKT residual
of the returned coefficients. This solver can change projected cell states
relative to the earlier float32 iteration at a fixed iteration budget.

### Reconstruct individual stages

The two commands below accept the same VIPER download list. The first
builds the gene catalog and all observed HGNC and UniProt memberships.
The second keeps all perturbed cells, filters non-targeting controls
with control-derived QC intervals and stops after learning the control
programs. Each command prints the path to its output pointers.

```bash
python -m rico.commands.reconstruct annotations "$sources"
python -m rico.commands.reconstruct controls "$sources"
```

Set `sources` to the `source_inputs.json` written by the downloads.
For a later `responses` run, pass the output list from `controls` as both
`--source-inputs` and `--source-artifacts` to reuse the fitted bank.
The control-state stage projects controls, FIT and TUNE cells once.
The response stage requires complete FIT and TUNE projections.
Use `foundation`, `family` and `dataset` for the other reconstruction steps.

Downloaded GenePT and regulatory-model outputs remain external source inputs;
this command does not retrain their upstream models.

The selected transformations remain all-treated OT against the QC-selected
controls, separate family regressions for the main model and control predictor,
STRING interaction features for MIL, and zero added
expression correction with MIL control conditioning retained. STRING replaces
MIL's interaction-identity graph; the control predictor still uses its separate
physical-interaction and CORUM blocks.

## Train from the reconstructed inputs

Training is explicit:

```bash
.venv/bin/python -m rico.commands.model_pipeline run \
  --model both --run-id source_to_score --train
```

This fits fresh weights using the saved control bank. MIL uses seeds 123464–123466.
Hopfield uses `123457`, `123458`, and `123459`. Training settings are read from
the paper study's configuration files. Existing publishers select on
TUNE and retain HOLD predictions and benchmark results. The pipeline saves each candidate before independent confirmation. VIPER
must reproduce the benchmark before RICO writes the inference index. A
verified result establishes reproducibility. It makes no performance claim
beyond the recorded score. The command leaves the published model unchanged.

Resume an interrupted invocation with the same arguments and `--resume`:

```bash
.venv/bin/python -m rico.commands.model_pipeline run \
  --model both --run-id source_to_score --train --resume
```

VIPER rechecks the frozen plan and its attempt history. A failed attempt
can repeat HTTP downloads, including the atlas. A completed reconstruction
reuses its saved run. Keep the original source credentials available on retry.

Changed configurations or named input bindings require a new run ID. JSON
mapping order does not change those settings. A completed training seed is
reused even if creating its inference index previously failed. An interruption
inside a native command is handled by that command's verified stage reuse.

## Predict from a saved checkpoint

Each completed training seed receives an inference index:

```bash
.venv/bin/python -m rico.commands.model_pipeline predict \
  --run experiments/source_to_score/records/mil_123464_inference.json \
  --split hold --output experiments/source_to_score/mil_hold.npz

.venv/bin/python -m rico.commands.model_pipeline predict \
  --run experiments/source_to_score/records/hopfield_123457_inference.json \
  --split hold --output experiments/source_to_score/hopfield_123457_hold.npz
```

Prediction requires CUDA and the prepared input files. It checks the checkpoint
hash and uses the existing model construction and retrieval functions. MIL also
checks the checkpoint's prepared-input manifest hash. The prediction file
contains expression deltas, perturbation IDs, gene IDs, split and checkpoint
hash. Prediction does not open scoring truth. Existing output files are rejected
before a forward pass.

These queries must already be represented in the prepared TUNE/HOLD inputs.
Arbitrary new genes require corresponding prepared prior and query inputs.
The inference index records a confirmed VIPER checkpoint. Hopfield reads its
FIT values, keys and queries from the same run. MIL opens its recorded manifest
and response data. Cross-host prediction requires published artifacts and
access to their backing store.

## Evaluate saved predictions

For native evaluation outputs containing both `prediction` and `target`:

```bash
.venv/bin/python -m rico.commands.model_pipeline evaluate \
  --predictions /absolute/path/to/native/predictions.npz
```

For predictions created by `predict`, supply the matching split's benchmark
truth file from the producing benchmark run:

```bash
.venv/bin/python -m rico.commands.model_pipeline evaluate \
  --predictions experiments/source_to_score/mil_hold.npz \
  --truth /absolute/path/to/hold_truth.npz
```

Evaluation checks perturbation and gene order, rejects nonfinite arrays, and
computes the official Pearson delta implementation on CPU. It prints the score
as JSON. TUNE and HOLD require their corresponding truth; the original truth
bundle must first be split by the existing benchmark preparation stage.

## Files produced

- `experiments/<run-id>/pipeline.json`: final dataset manifests and completed
  per-seed publication results, including their candidate run paths.
- `experiments/<run-id>/records/reconstruction/`: configuration bindings,
  the frozen VIPER plan reference and a manifest for each requested model.
- `experiments/<run-id>/records/<model>_<seed>.json`: completed training result
  and its input/configuration binding.
- `experiments/<run-id>/records/<model>_<seed>_inference.json`: checkpoint hash
  and prepared files needed by the prediction command.
- Native reconstruction/training directories under `experiments/`: resolved
  runs, stage artifacts, attempts and benchmark results. VIPER retries failed
  attempts against the frozen plan. A successful reconstruction supplies the
  same artifact pointers on resume.

[Validation reports](../archive/quality/turnkey-cli-20261007/) distinguish fixture
integration from the CPU check of existing outputs. A new original-source
numerical execution through the orchestration command remains unperformed.
Fresh prepared-input training and exact checkpoint inference have been exercised
for both models; current native benchmark confirmations are linked above.
