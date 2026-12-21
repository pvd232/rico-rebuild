> The [turnkey CLI](TURNKEY_MODEL_CLI.md) now connects the source reconstruction
> commands and writes native model-input references automatically. It also
> exposes checkpoint prediction, CPU evaluation and saved-output smoke checks.
> [Current model records](../models/) identify the selected checkpoints;
> MIL uses its independently confirmed native checkpoint. The lower-level
> examples below remain available for individual stages and experiments.

# Model pipelines and Viper ownership

The [final models](ORIGINAL_SOURCE_MODELS.md) use zero added expression
correction. MIL retains learned control conditioning; Hopfield uses Family64
queries and the FIT response bank. The [input inventory](MODEL_INPUT_INVENTORY.md)
traces their source data. The graphs below also describe the distribution and
direct-ridge comparison variants.

The current recipes have explicit artifact graphs in
[`rico.plans.mil`](../src/rico/plans/mil.py) and
[`rico.plans.asymmetric_hopfield`](../src/rico/plans/asymmetric_hopfield.py).
Stage functions own declared file access and persistence. Numerical modules own
tensor computation. Registered metrics compute measurements from tensors or
prediction artifacts. Commands create execution environments and submit plans.

## Recover the historical model inputs with VIPER

Use this path to check the migration against historical RICO. The recovered
Family64 coordinates use the historical annotation vocabulary. A run with
6,766 annotations requires a new Family64 fit and downstream assembly.

Each checked-in reference in `configs/inputs/control_comparison_*.json`
pins a run by file length and SHA-256. The recovery command verifies that
record, the successful attempt, and the producer stage in sequence. It checks
the declared output path and data role against the saved file, then gives
VIPER the archived URL, length and SHA-256. The frozen request version lists
the run, attempt and stage hashes followed by the stage ID and output name.
The new provenance graph begins at the download of the archived file.
The historical records document the computations before that boundary.

Run from a clean checkout with the source and `uv.lock` committed. The active
Google account needs read access to the archive. Pass a short-lived token to
the recovery process alone. Each invocation prints its own `source_inputs.json`
path. Keep all three paths in the same VIPER workspace.

```bash
recover_sources() {
    RICO_DATA_TOKEN="$(gcloud auth print-access-token)" \
        uv run --locked python -m rico.commands.recover_model_sources "$1"
}
HOPFIELD_SOURCES="$(recover_sources hopfield)"
MIL_SOURCES="$(recover_sources mil)"
BENCHMARK_SOURCES="$(recover_sources benchmark)"
```

The Hopfield group contains the six shared files. The MIL group includes
those six and nine additional files. The benchmark group has its own
download run for the HOLD split and truth. Supply its pointer file separately
to both commands. The dataset stages receive no HOLD outcomes.

```bash
uv run --locked python -m rico.commands.reconstruct dataset --model hopfield \
    --source-inputs "$HOPFIELD_SOURCES" --benchmark-inputs "$BENCHMARK_SOURCES"
uv run --locked python -m rico.commands.reconstruct dataset --model mil \
    --source-inputs "$MIL_SOURCES" --benchmark-inputs "$BENCHMARK_SOURCES"
```

Both assembly commands target an L4 and print a `model_inputs.json` path. To
reconstruct HOLD truth from the original cells, recover `hopfield-atlas`
instead of `hopfield` and omit `--benchmark-inputs` on the Hopfield command.
This adds the control-state projection and about 13 GB of atlas downloads.

## Fit shared Family64 for the full annotation baseline

The two models use one predicted 64-dimensional response profile per
perturbed gene. Its features comprise 676 HGNC groups, 5,628 GO terms and
462 UniProt keywords. Each protein accession assigned to a gene contributes
its annotations. A term shared by several accessions still contributes one
binary entry. Columns follow lexical order, so compare designs by term name.

The regression uses the same FIT response coordinates and ridge penalty
of 100,000 as the historical model. The 1,703 FIT genes determine the
column means, scales and regression coefficients. The resulting model
predicts coordinates for all 2,057 genes. The separate control predictor
and response dictionary retain their historical values.

Use the recovery function above to obtain the annotation files and MIL
sources. The MIL list contains all six inputs that Hopfield needs. The new
lists below point both models at the same Family64 file. Use those lists
for dataset assembly and supply the independent benchmark as before.

```bash
ANNOTATIONS="$(recover_sources annotations)"
FAMILY_DIR="$(uv run --locked python -m rico.commands.reconstruct family \
    --annotations "$ANNOTATIONS" --source-inputs "$MIL_SOURCES" --device cpu)"
HOPFIELD_SOURCES="$FAMILY_DIR/hopfield_sources.json"
MIL_SOURCES="$FAMILY_DIR/mil_sources.json"
```

Choose `--device cuda` for the L4. The CPU and GPU use the same ridge
solver with double-precision arithmetic and save float32 predictions.

## Historical stage documentation

The original design follows Viper's [stage guide](https://github.com/pvd232/viper/blob/a6bc9452a04796fa17397896903bdc13e8afd8bb/docs/how-to/stages.md)
and [metric guide](https://github.com/pvd232/viper/blob/a6bc9452a04796fa17397896903bdc13e8afd8bb/docs/how-to/metrics-and-benchmarks.md).
The active VIPER revision is pinned in `pyproject.toml` and `uv.lock`.

## MIL artifact graph

```mermaid
flowchart TD
    D["Original-source response, cell and prior tensors"]
    F["Shared Family64<br/>6,757 annotations → 64 coordinates"]
    C["Dedicated control predictor<br/>separate Family64 + CORUM"]
    R["Response coordinates"]
    T["Cell teacher"]
    G["Canonical donor proxies"]
    M["MIL response predictor"]
    E["Predictions<br/>5,000 response genes"]
    D -->|"matched responses"| R
    D -->|"control inputs"| C
    D -->|"cells"| T
    F -->|"gene identities"| T
    F -->|"gene identities"| M
    F -->|"gene similarities"| G
    C -->|"control context"| T
    C -->|"control context"| M
    R -->|"response targets"| T
    T -->|"response neighborhoods"| M
    G -->|"eligible donors"| M
    M -->|"selected checkpoint"| E
    class D,F data
    class C,R,T,G,M model
    class E output
    classDef data fill:#115e59,stroke:#5eead4,color:#ffffff,stroke-width:2px
    classDef model fill:#312e81,stroke:#a5b4fc,color:#ffffff,stroke-width:2px
    classDef output fill:#1e3a8a,stroke:#60a5fa,color:#ffffff,stroke-width:2px
    linkStyle default stroke:#64748b,stroke-width:2px
```

| Stage | Declared computation and output | Numerical owner |
|---|---|---|
| `response_coordinates` | Apply the frozen encoder and coordinate frames to FIT matched responses; emit donor coefficients, 64D annotation targets, response-graph observations, anchors, and normalization. Exact replay is required. | `stages/mil/response.py`; frozen tensor transforms |
| `predict_control_state` | Apply the retained control MLP, compute probabilities, and apply FIT probability moments. The existing gene shifts and predictor weights remain fixed. | `domain/ctrl19_holdout.py` |
| `canonical_proxy_geometry` | FIT-standardize Family64, normalize rows, and compute gene-to-FIT cosine similarity for graph proxies. | `domain/mil/inputs.py` |
| `initialize_cell_teacher` | Fit the initial teacher for 25 epochs. Preserve weights, AdamW state, donor keys, and cell visitation state. | `domain/mil/training.py`; `teacher.py` |
| `train_shared_program` | Alternate predictor passes and teacher updates; select checkpoints by TUNE Pearson Δ. | `domain/mil/training.py` |
| `evaluate_response` | Strictly reload the selected checkpoint, predict declared held-out rows, and persist predictions with aligned targets and axes. | `domain/mil/inference.py` |

The annotation fit belongs to original-source reconstruction, before final
model-input assembly. MIL receives the completed shared Family64 through its
dependency artifact. It applies canonical proxy geometry to that shared fit.
Main Family64 excludes CORUM; the dedicated control predictor
retains its separate Family64 and CORUM inputs.

The response basis, Interaction112, regulatory topology, mechanism evidence,
gene axes, cell pool and control checkpoint come from the original-source plans.
Native model commands consume explicit Viper run references supplied with
`--model-inputs`. The adopted input lists in `configs/inputs/` identify the
completed direct baseline.

### Coupled architectural components

| Component | Tensor/function owner | Fitting boundary |
|---|---|---|
| 176D student identity and query projection | `mil/query.py` | Coupled predictor training |
| Heterogeneous graph encoder and cis evidence maps | `mil/graph_encoder.py`, `regulatory_response_graph.py`, `typed_regulatory_response_graph.py` | Coupled predictor training |
| Learned identity metric | `mil/query.py`, `mil/context.py` | Coupled predictor training |
| Mechanistic program activity and rank-32 decoder | `mil/programs.py`, `decoder.py` | Coupled predictor training |
| Canonical donor proxy refresh and withholding | `mil/retrieval.py`, `inputs.py` | Within each training pass, with immutable proxy geometry |
| Teacher attention and response heads | `mil/teacher.py` | Initial teacher stage, then alternating training |
| Loss terms and optimizer groups | `loss/mil/objective.py`, `mil/optimization.py` | Coupled predictor training |

These layers share forward graphs, gradients, and optimizer updates. Their
parameters are saved together in the model checkpoint. Teacher updates continue
after every predictor pass. The initial teacher checkpoint is an independent
artifact; subsequent teacher and predictor updates belong to the same stage.

## Selected Hopfield artifact graph

```mermaid
flowchart TD
    D["Original-source responses and priors"]
    F["Shared Family64<br/>6,757 annotations → 64 coordinates"]
    K["Response donor keys"]
    T["Response-neighborhood teacher"]
    H["Shared asymmetric encoder"]
    B["Encoded donor memory"]
    Q["Encoded gene queries"]
    E["Response retrieval<br/>5,000 response genes"]
    D -->|"FIT responses"| K
    D -->|"FIT responses"| T
    F -->|"query identities"| H
    K -->|"donor view"| H
    T -->|"response neighborhood targets"| H
    H -->|"donor embeddings"| B
    H -->|"query embeddings"| Q
    B -->|"donor responses"| E
    Q -->|"retrieval weights"| E
    class D,F data
    class K,T,H model
    class B,Q,E output
    classDef data fill:#115e59,stroke:#5eead4,color:#ffffff,stroke-width:2px
    classDef model fill:#312e81,stroke:#a5b4fc,color:#ffffff,stroke-width:2px
    classDef output fill:#1e3a8a,stroke:#60a5fa,color:#ffffff,stroke-width:2px
    linkStyle default stroke:#64748b,stroke-width:2px
```

| Stage | Artifact |
|---|---|
| `select_family64` | Apply the declared split artifact to canonical Family64; validate supervised membership and catalog file bytes |
| `hopfield_inputs` | Assemble the response bank and query inputs with the selected Family64 rows; validate identity order |
| `donor_key_geometry` | FIT-only decoded-gene metric, SVD64 projection, centering/scaling, and donor keys |
| `response_teacher` | FIT decoded-response Pearson neighborhoods; entropy-matched temperature multiplied by 1.4 |
| `loss_calibration` | Fixed KL and matched-gene MSE weights from canonical-seed FIT gradient norms |
| `train_hopfield` | Shared 192→384→384→128 encoder, optimizer/RNG resume state, and TUNE-selected checkpoint/readout |
| `donor_memory` | Selected-checkpoint donor embeddings, FIT response values, and retrieval policy |
| `encode_queries` | Selected-checkpoint TUNE/HOLD query embeddings and frozen control shifts |
| `evaluate_hopfield` | Predictions, aligned scoring targets, perturbation/gene axes, and registered Pearson Δ |

Queries supply Family64 gene identities; donors supply decoded-white response
keys. The shared encoder learns jointly from these two views.
The adopted benchmark training temperature is 0.075. The 180-update schedule and TUNE policy search
match the selected September 27 implementation. Numerical components are under
`domain/hopfield/asymmetric/`; their operations belong to the numerical model package.

Canonical responses, queries, validation truth, Family64, catalog and split
membership come from the completed original-source Hopfield assembly. Main
Family64 is the same supervised fit consumed by MIL. `select_family64` checks
the ordered gene identities and FIT membership. Viper retains the assembled
bundle's `validation` role; benchmark truth is separate.

## Metrics, roles, and reuse

- `pearson_delta` is the canonical reporting/benchmark metric. MIL TUNE selection
  calls the same function and persists its score and selected prediction arrays.
- `shared_program_objective` recomputes MIL loss terms from tensor inputs.
- `hopfield_objective` recomputes the weighted Hopfield objective.
- `hopfield_selection_pearson` preserves the original float32 selection statistic.
- `reconstruction_mse` evaluates the initial teacher's standardized coefficient
  reconstruction from saved prediction/target arrays.

Training stages receive FIT and validation artifacts. Benchmark truth is
published in a separate run and enters evaluation through stored artifact
references. Evaluation checks perturbation order and available gene axes.
Every component stage uses `file_access="declared"` and `input_roots="download"`.
Viper verifies the complete ancestry of each input, including artifacts from
prior runs, before invoking the stage.
Reusable preparation, teacher initialization, and embedding stages request
`reuse="verified"`. Matching and artifact verification belong to Viper.

Each training stage writes a model and a Viper `ResumeState`. The initial MIL
teacher continuation actively restores its optimizer and cell-visitation state.
The terminal model-stage resume artifacts retain optimizer, model, RNG, and
epoch information; automatic mid-run resumption is outside these entry points.

## Original-source preparation

The shared [source foundation](../src/rico/plans/source_foundation.py) connects
the original Figshare K562 atlas, Harvard GEARS archive, MANTRA immediate-early
gene definitions, HGNC complete set, and UniProt responses. It builds the cell
selection, slim atlas, control and response gene panels, canonical identities,
UniProt coverage index, and the 6,766-column annotation membership matrix.
The annotation stage joins all HGNC group and GO memberships and retains the
selected model's keyword vocabulary. Every build requires native download ancestry.
Expected UniProt response hashes identify the provider bytes in authored
configuration.

HGNC uses the exact September 17 provider response retained in its sealed
Download snapshot. The live complete-set endpoint changed on October 2.
The [source catalog](../configs/priors/source_catalog.json) preserves the
original provider URL, response hash, byte count, and release identity while
selecting the immutable replay URL. Its `RICO_DATA_TOKEN` credential is scoped
to that storage origin and enters the native HTTP client.

```bash
python -m rico.commands.reconstruct foundation \
  --experiment-id model_source_foundation
```

Both models use all original treated cells, including cells excluded by the
atlas QC filter. They share matched-control response means and global-control
scoring truth. QC-selected controls define the reference population. The
control predictor retains its separate QC response targets and Family64 from
annotation, physical PPI and CORUM inputs. Mixed PPI/Joung diffusion is removed.
Main Family64 uses the complete 6,766-column annotation design.

The [shared Family64 stage](../src/rico/stages/priors/family.py) fits those
annotations against the rebuilt FIT response coordinates. Its output contains
the same 64 coordinates for teacher, student, proxy and Hopfield consumers.
The stage accepts the annotation matrix, its source metadata, the gene catalog,
the response geometry and the ordered partition. It requires download ancestry
for each input. The separate control Family64 and its PPI and CORUM inputs remain
outside this stage.

```bash
python -m rico.commands.reconstruct family --annotations "$ANNOTATIONS" --source-inputs "$MIL_SOURCES"
```

`family_sources.json` maps `memberships`, `annotation_metadata`, `catalog`,
`response_geometry` and `partitions` to native Viper run-artifact references.
Unit tests check numerical fitting and consumer alignment. The completed native
Family64 fit is included in both current model-input assemblies.

The completed run writes `source_inputs.json`, containing native references to
its outputs. This command prepares the shared source foundation. Response,
control, graph, and final model-tensor preparation must also precede training
to establish original-source ancestry for both models.

The [annotation rebuild](../experiments/modern_annotations_original_source_rebuild/runs/canonical/01M450ZPB3R6BY6ZVEYYC3RAPP/resolved.yaml)
completed on CPU from HGNC and all 33 UniProt responses. Viper verified the
catalog's original download ancestry and required download ancestry for both
build stages. A separate comparison joined rows by HGNC ID and matched every
membership across 2,057 genes and 6,757 columns (13,899,149 values).
The [comparison record](../archive/quality/model-input-downloads-20261004/raw-annotation-parity.json)
covers annotations only. The response, control, graph and final model-tensor stages have also completed;
the references below identify their assembled outputs.

## Reconstructed model inputs and execution

[`configs/inputs/mil.json`](../configs/inputs/mil.json) and
[`configs/inputs/hopfield.json`](../configs/inputs/hopfield.json) reference the
completed direct all-treated OT assemblies on the stopped GPU VM’s persistent
disk. Their source records trace Atlas, GEARS and the biological priors. Both
assemblies use all original FIT/TUNE treated cells for OT, QC-selected controls
and the same 1,703-gene FIT population. Joung is excluded from both main models and the control predictor.

Both models consume the shared 6,766-column annotation fit as 64 Family64
coordinates. MIL training uses those assembled coordinates directly. Its complete
control predictor retains separate Family64, physical PPI and CORUM inputs.
HOLD truth has the `benchmark` role and enters only the evaluation graph.

Private storage credentials enter through `RICO_DATA_TOKEN`, authorized only for
`https://storage.googleapis.com:443`. Credentials are excluded from saved
requests and receipts. In the declared project environment:

```bash
export RICO_DATA_TOKEN="$(gcloud auth print-access-token)"
python -m rico.commands.publish_mil_benchmark \
  --model-inputs path/to/native-mil-input-references.json \
  --config configs/shared_program_modern_baseline.json \
  --experiment-id mil_components

python -m rico.commands.publish_hopfield_benchmark \
  --model-inputs path/to/native-hopfield-input-references.json \
  --seed 123457 --experiment-id hopfield_components
```

The model commands require completed reconstruction references. The input paths
above are also their defaults. To assemble a new dataset, use
`rico.commands.reconstruct dataset --model mil` or `rico.commands.reconstruct dataset --model hopfield`
with references to the completed response, annotation, control and prior builds.
Each assembly retains `model_inputs.json`; cloud promotion makes those references
portable. Downstream stages verify the original download ancestry.

Each model command writes `publication.json` inside its candidate run. The default
requests independent Viper benchmark confirmation; `--candidate-only` runs the
candidate alone. Hopfield `--publish-cloud` promotes the candidate run graph
after independent confirmation succeeds. The active model pointers link the
complete published benchmark results and their cloud checkpoint references.

For direct CUDA replay checks use `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Native workers
enforce their declared runtime policy. Historical measurements remain unchanged.
