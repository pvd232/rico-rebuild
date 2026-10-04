# Model pipelines and Viper ownership

The current recipes have explicit artifact graphs in
[`rico.plans.shared_program`](../src/rico/plans/shared_program.py) and
[`rico.plans.asymmetric_hopfield`](../src/rico/plans/asymmetric_hopfield.py).
Stage functions own declared file access and persistence. Numerical modules own
tensor computation. Registered metrics compute measurements from tensors or
prediction artifacts. Commands create execution environments and submit plans.

The design follows Viper's [stage guide](https://github.com/pvd232/viper/blob/f1559e581514c414aa0d73e6efc992996e04f47f/docs/how-to/stages.md)
and [metric guide](https://github.com/pvd232/viper/blob/f1559e581514c414aa0d73e6efc992996e04f47f/docs/how-to/metrics-and-benchmarks.md).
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
| `response_coordinates` | Apply the frozen encoder and coordinate frames to FIT matched responses; emit donor coefficients, 64D annotation targets, response-graph observations, anchors, and normalization. Exact replay is required. | `stages/shared_program/response.py`; frozen tensor transforms |
| `predict_control_state` | Apply the retained control MLP, compute probabilities, and apply FIT probability moments. The existing gene shifts and predictor weights remain fixed. | `domain/ctrl19_holdout.py` |
| `annotation_memberships` | Join complete binary HGNC/GO/keyword memberships to model rows through canonical HGNC IDs. Output: 2,057 × 6,757. | `identifiers.py`; `stages/shared_program/preparation.py` |
| `fit_family64` | FIT-centered/scaled float64 ridge against 1,703 × 64 response coordinates. Output: 2,057 × 64 shared by teacher, student, and canonical proxies. | `priors/supervised_family.py` |
| `canonical_proxy_geometry` | FIT-standardize Family64, normalize rows, and compute gene-to-FIT cosine similarity for graph proxies. | `domain/shared_program/inputs.py` |
| `initialize_cell_teacher` | Fit the initial teacher for 25 epochs. Preserve weights, AdamW state, donor keys, and cell visitation state. | `domain/shared_program/training.py`; `teacher.py` |
| `train_shared_program` | Alternate predictor passes and teacher updates; select checkpoints by TUNE Pearson Δ. | `domain/shared_program/training.py` |
| `evaluate_response` | Strictly reload the selected checkpoint, predict declared held-out rows, and persist predictions with aligned targets and axes. | `domain/shared_program/inference.py` |

The optional annotation subgraph accepts `catalog` and `memberships` artifacts.
Supplying an already fitted Family64 dependency makes reuse explicit at that
boundary. The main Family64 source matrix contains 6,757 annotation columns and has no CORUM
source columns. The separate control branch preserves its existing sources.

The fixed response basis and its encoder, Interaction112, regulatory topology,
mechanism evidence, gene axes, cell pool, and control checkpoint are authenticated
external artifacts. Their original producers remain identified by the frozen
input manifest. The current component graph applies those fitted transforms;
it does not claim to retrain their historical producers.

### Coupled architectural components

| Component | Tensor/function owner | Fitting boundary |
|---|---|---|
| 176D student identity and query projection | `shared_program/query.py` | Coupled predictor training |
| Heterogeneous graph encoder and cis evidence maps | `shared_program/graph.py`, `resident_regulatory_graph.py`, `typed_regulatory_response_graph.py` | Coupled predictor training |
| Learned identity metric | `balanced_identity_metric.py`, `direct_identity_metric.py` | Coupled predictor training |
| Mechanistic program activity and rank-32 decoder | `shared_program/programs.py`, `decoder.py` | Coupled predictor training |
| Canonical donor proxy refresh and withholding | `shared_program/proxies.py`, `inputs.py` | Within each training pass, with immutable proxy geometry |
| Teacher attention and response heads | `shared_program/teacher.py` | Initial teacher stage, then alternating training |
| Loss terms and optimizer groups | `shared_program/objective.py`, `optimization.py` | Coupled predictor training |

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
`domain/hopfield/selected/`; they have no experiment-runner or Viper dependency.

The canonical input directory contains separate response-bank, query, validation,
Family64, catalog and split files. Split membership is a declared input to
`select_family64`. The recipe checks that the supervised partition is FIT.
Viper conservatively retains the source bundle's `validation` lineage.
The key, teacher and calibration stages receive the separated response bank.

Historical conversion is an explicit one-time command:
`python -m tools.migrations.hopfield_inputs`. It authenticates source bytes and
writes a migration receipt. Its implementation is outside the model package.
The current plan consumes the resulting canonical artifacts directly.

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
Every component stage uses `file_access="declared"`.
Reusable preparation, teacher initialization, and embedding stages request
`reuse="verified"`. Matching and artifact verification belong to Viper.

Each training stage writes a model and a Viper `ResumeState`. The initial MIL
teacher continuation actively restores its optimizer and cell-visitation state.
The terminal model-stage resume artifacts retain optimizer, model, RNG, and
epoch information; automatic mid-run resumption is outside these entry points.

## Execution

Current MIL, including native main Family64 fitting:

```bash
python -m rico.commands.publish_shared_program_benchmark \
  --input-dir inputs/family64_no_corum_all \
  --annotation-input-dir inputs/modern_annotation_sources \
  --config configs/shared_program_modern_baseline.json \
  --experiment-id mil_components
```

Selected Hopfield:

```bash
python -m rico.commands.publish_hopfield_benchmark \
  --input-dir inputs/hopfield/modern_family64 \
  --preset expanded --seed 123457 \
  --experiment-id hopfield_components
```

The default Hopfield benchmark consumes `inputs/hopfield/modern_family64/`
and uses temperature 0.075. Its Family64 artifact contains coordinates derived
from 6,757 HGNC-group, GO and UniProt-keyword columns. The three-source ablation
and its old plan are archived with their source-pinned run receipts.

The input directory also contains aligned `hold_truth.npz` with `perts` and
`historical` arrays for separate benchmark publication.
The Hopfield --publish-cloud option promotes the complete candidate graph after
independent verification and exact adopted-checkpoint/score checks.
The two commands support `--candidate-only`; the default also requests independent
Viper benchmark confirmation.

For direct CUDA parity checks use the published deterministic startup setting
`CUBLAS_WORKSPACE_CONFIG=:4096:8`. Native workers enforce their declared runtime
policy. Historical scores and source-pinned receipts remain unchanged.
