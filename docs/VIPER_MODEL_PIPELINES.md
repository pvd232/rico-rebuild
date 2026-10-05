# Model pipelines and Viper ownership

The current recipes have explicit artifact graphs in
[`rico.plans.mil`](../src/rico/plans/mil.py) and
[`rico.plans.asymmetric_hopfield`](../src/rico/plans/asymmetric_hopfield.py).
Stage functions own declared file access and persistence. Numerical modules own
tensor computation. Registered metrics compute measurements from tensors or
prediction artifacts. Commands create execution environments and submit plans.

The design follows Viper's [stage guide](https://github.com/pvd232/viper/blob/cdf3711fdd272812a36e58cd6aa2872deb198509/docs/how-to/stages.md)
and [metric guide](https://github.com/pvd232/viper/blob/cdf3711fdd272812a36e58cd6aa2872deb198509/docs/how-to/metrics-and-benchmarks.md).
The repository dependency remains pinned to that Viper revision.

## MIL artifact graph

```mermaid
flowchart TD
    A["Frozen response and control artifacts"] --> R["Response coordinates"]
    A --> C["Control predictor inference"]
    A --> F["FIT annotation ridge"]
    N["Canonical annotation memberships"] --> F
    F --> G["Canonical graph proxy geometry"]
    R --> T["Initial cell teacher"]
    C --> T
    F --> T
    T --> J["Alternating teacher and predictor training"]
    G --> J
    R --> J
    C --> J
    J --> E["Held-out prediction and Pearson Δ"]
```

| Stage | Declared computation and output | Numerical owner |
|---|---|---|
| `response_coordinates` | Apply the frozen encoder and coordinate frames to FIT matched responses; emit donor coefficients, 64D annotation targets, response-graph observations, anchors, and normalization. Exact replay is required. | `stages/mil/response.py`; frozen tensor transforms |
| `predict_control_state` | Apply the retained control MLP, compute probabilities, and apply FIT probability moments. The existing gene shifts and predictor weights remain fixed. | `domain/ctrl19_holdout.py` |
| `annotation_memberships` | Join complete binary HGNC/GO/keyword memberships to model rows through canonical HGNC IDs. Output: 2,057 × 6,757. | `identifiers.py`; `stages/mil/preparation.py` |
| `fit_family64` | FIT-centered/scaled float64 ridge against 1,703 × 64 response coordinates. Output: 2,057 × 64 shared by teacher, student, and canonical proxies. | `priors/supervised_family.py` |
| `canonical_proxy_geometry` | FIT-standardize Family64, normalize rows, and compute gene-to-FIT cosine similarity for graph proxies. | `domain/mil/inputs.py` |
| `initialize_cell_teacher` | Fit the initial teacher for 25 epochs. Preserve weights, AdamW state, donor keys, and cell visitation state. | `domain/mil/training.py`; `teacher.py` |
| `train_shared_program` | Alternate predictor passes and teacher updates; select checkpoints by TUNE Pearson Δ. | `domain/mil/training.py` |
| `evaluate_response` | Strictly reload the selected checkpoint, predict declared held-out rows, and persist predictions with aligned targets and axes. | `domain/mil/inference.py` |

The optional annotation subgraph accepts `catalog` and `memberships` artifacts.
Supplying an already fitted Family64 dependency makes reuse explicit at that
boundary. The main Family64 source matrix contains 6,757 annotation columns and excludes CORUM
source columns. The separate control branch preserves its existing sources.

The fixed response basis and its encoder, Interaction112, regulatory topology,
mechanism evidence, gene axes, cell pool, and control checkpoint are authenticated
prepared dataset files acquired by native Viper downloads. Their original producers remain identified by the frozen
input manifest. The current component graph applies those fitted transforms;
their historical fitting remains outside the current component graph.

### Coupled architectural components

| Component | Tensor/function owner | Fitting boundary |
|---|---|---|
| 176D student identity and query projection | `mil/query.py` | Coupled predictor training |
| Heterogeneous graph encoder and cis evidence maps | `mil/graph.py`, `resident_regulatory_graph.py`, `typed_regulatory_response_graph.py` | Coupled predictor training |
| Learned identity metric | `balanced_identity_metric.py`, `direct_identity_metric.py` | Coupled predictor training |
| Mechanistic program activity and rank-32 decoder | `mil/programs.py`, `decoder.py` | Coupled predictor training |
| Canonical donor proxy refresh and withholding | `mil/proxies.py`, `inputs.py` | Within each training pass, with immutable proxy geometry |
| Teacher attention and response heads | `mil/teacher.py` | Initial teacher stage, then alternating training |
| Loss terms and optimizer groups | `mil/objective.py`, `optimization.py` | Coupled predictor training |

These layers share forward graphs, gradients, and optimizer updates. Their
parameters are saved together in the model checkpoint. Teacher updates continue
after every predictor pass. The initial teacher checkpoint is an independent
artifact; subsequent teacher and predictor updates belong to the same stage.

## Selected Hopfield artifact graph

```mermaid
flowchart TD
    D["Declared response and query artifacts"] --> F["FIT response bank"]
    D --> Q["Query identities and validation truth"]
    A["Modern MIL Family64 artifact"] --> R["Canonical Family64 alignment"]
    S["Declared split membership"] --> R
    F --> R
    Q --> R
    R --> M
    F --> K["Decoded-white donor keys"]
    F --> T["Response-neighborhood teacher"]
    K --> L["FIT loss calibration"]
    T --> L
    L --> M["Encoder training and TUNE policy selection"]
    K --> M
    T --> M
    Q --> M
    M --> B["Encoded donor memory"]
    M --> X["Encoded queries"]
    B --> E["Held-out retrieval and Pearson Δ"]
    X --> E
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

Queries use [zero64, zero64, Family64]; donors use [zero64, response-key64,
zero64]. The shared encoder is trained jointly through both views.
The adopted benchmark training temperature is 0.075. The 180-update schedule and TUNE policy search
match the selected September 27 implementation. Numerical components are under
`domain/hopfield/asymmetric/`; their operations belong to the numerical model package.

The Hopfield source declaration names separate response-bank, query, validation,
Family64, catalog and split downloads. Split membership is a declared input to
`select_family64`. The recipe checks that the supervised partition is FIT.
Viper conservatively retains the source bundle's `validation` lineage.
The key, teacher and calibration stages receive the separated response bank.

Historical conversion is an explicit one-time command:
`python -m tools.migrations.hopfield_inputs`. It authenticates source bytes and
writes a migration receipt. Its implementation is outside the model package.
The current plan consumes downloaded releases of those canonical files.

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
UniProt coverage index, and the 6,757-column annotation membership matrix.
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
python -m rico.commands.rebuild_source_foundation \
  --experiment-id model_source_foundation
```

Both models use all original treated cells, including cells excluded by the
atlas QC filter. They share matched-control response means and global-control
scoring truth. QC-selected controls define the reference population. The
control predictor retains its separate QC response targets and its existing
Family64, PPI, regulatory and CORUM inputs; repairing that regulatory prior is
separate work. Main Family64 uses only the complete 6,757-column HGNC and UniProt annotation
design. Joung remains confined to the existing control regulatory prior.

The [shared Family64 stage](../src/rico/stages/priors/family.py) fits those
annotations against the rebuilt FIT response coordinates. Its output contains
the same 64 coordinates for teacher, student, proxy and Hopfield consumers.
The stage accepts the annotation matrix, its source metadata, the gene catalog,
the response geometry and the ordered partition. It requires download ancestry
for each input. The separate control Family64 and its regulatory prior remain
outside this stage.

```bash
python -m rico.commands.rebuild_family --source-inputs family_sources.json
```

`family_sources.json` maps `memberships`, `annotation_metadata`, `catalog`,
`response_geometry` and `partitions` to native Viper run-artifact references.
Unit tests check numerical fitting and consumer alignment. A completed native
run is still required to establish the rebuilt model coordinates.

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
covers annotations only. Complete model-input reconstruction also requires the
response, control, graph and model-tensor stages.

## Released dataset downloads and execution

[`configs/inputs/mil.json`](../configs/inputs/mil.json) and
[`configs/inputs/hopfield.json`](../configs/inputs/hopfield.json) identify the
released prepared datasets by HTTP URL, immutable storage revision, SHA-256 and
byte count. Each file has its own native Download stage. HOLD truth has the
`benchmark` role and enters a separate truth-publication stage. Training receives
FIT and validation files through completed-run artifact references.

These downloads establish the identity of the released prepared datasets.
Original Atlas, GEARS and prior preparation remains outside this boundary;
the original ancestry belongs to those preparation stages.
MIL's complete control-state predictor and its separate Family64 and CORUM
inputs remain inside the byte-identical dependency file.

Private storage credentials enter through `RICO_DATA_TOKEN`, authorized only for
`https://storage.googleapis.com:443`. Credentials are excluded from the saved
requests and receipts. In the declared project environment:

```bash
export RICO_DATA_TOKEN="$(gcloud auth print-access-token)"
python -m rico.commands.publish_mil_benchmark \
  --sources configs/inputs/mil.json \
  --config configs/shared_program_modern_baseline.json \
  --experiment-id mil_components

python -m rico.commands.publish_hopfield_benchmark \
  --sources configs/inputs/hopfield.json \
  --seed 123457 --experiment-id hopfield_components
```

The commands acquire sources on CPU and execute the model graph on the declared
L4 runtime. Acquisition can also run independently:

```bash
python -m rico.commands.acquire_model_inputs \
  --model mil --experiment-id mil_dataset
```

The completed acquisition run retains `model_inputs.json`. Pass its path with
`--model-inputs` to reuse those completed download artifacts. Viper still
checks their download ancestry when downstream stages execute. The model commands require
artifact inputs.

Each model command writes `publication.json` inside its candidate run. The default
requests independent Viper benchmark confirmation; `--candidate-only` runs the
candidate alone. Hopfield `--publish-cloud` promotes the complete graph after
confirmation and exact adopted-checkpoint/score checks.

For direct CUDA parity checks use `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Native workers
enforce their declared runtime policy. Historical measurements remain unchanged.
