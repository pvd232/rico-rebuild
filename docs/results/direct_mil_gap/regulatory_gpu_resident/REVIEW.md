# Regulatory graph: GPU execution refactor

The reported run did not crash. Run `36673391364` completed successfully with raw
teacher distillation disabled: TUNE PD 0.6653563756, HOLD PD 0.6144232901. The paired
distillation-on run `36673106677` reached 0.6623397739 / 0.6181879518. Their common
reviewed model revision is `fcb9f4666d8670020669bc8b94ade969649ef873`. The disabled
arm improved TUNE and reduced HOLD; gate-gradient conflict alone therefore did
not establish that removing distillation improves generalization.

## Implementation and invariants

The refactor uses `ResidentRegulatoryEpisodes` and `ResidentTypedRegulatoryCore`.
The reference compiler and model remain available with `--execution reference`.
The state-dict names, trainable parameters, optimizer groups, scientific graph,
initialization and loss definition remain compatible with the reviewed model.

| Previous execution | Resident execution |
| --- | --- |
| Root IDs copied from CUDA to Python tuples on every pack lookup | Fixed full-split packs referenced directly; arbitrary batches gathered from CUDA CSR tables |
| CPU/NumPy concatenation and host-to-device topology uploads for withheld batches | Device gathers plus offsets assemble the same query graphs |
| Region and edge encoders repeated for overlapping chunks and checkpoint recomputation | All regions and evidence gates encoded once per `core.forward`, with gradients shared across chunks |
| Separate relation projection and segmented-reduction calls | Batched projections and a relation-indexed segmented softmax/reduction |
| Checkpoint recomputation despite substantial spare L4 memory | Retained device activations; checkpoint code remains an internal fallback |
| Hundreds of scalar norm transfers per training step | One stacked FP64 norm transfer, then host-side group summaries |
| Boolean retrieval-weight gather and scalar assertion | Asynchronous device assertion after masking excluded weights |

All 1,703 FIT queries still participate in the variable-projection reconstruction
on every step. Two-hop neighborhoods are complete; there is no edge cap, query
subsampling, mixed precision, TF32, teacher refit, calibration change, or reduced
diagnostic schedule. Student dropout and training batch shapes remain unchanged.
The graph chunk remains 64. Deterministic algorithms remain enabled.

Startup still loads and validates files and compiles topology on CPU. Training
features, graph tables, response values, static packs, learned activations and
model parameters reside on CUDA. Ragged CUDA shape discovery can synchronize;
training-stream receipts and diagnostics intentionally transfer small metadata
to the host. This is device-resident training, not a claim of zero CPU work or
zero synchronization.

```mermaid
flowchart TD
    A["Pinned assets and FIT values"] --> B["Compile topology once"]
    B --> C["CUDA CSR and fixed split packs"]
    C --> D["Withheld or ordinary LOO seeds"]
    A --> E["Region and joint gate encoders"]
    D --> F["Two typed attention layers"]
    E --> F
    F --> G["Student queries"]
    G --> H["Masked donor retrieval"]
    G --> I["Full FIT reconstruction"]
    H --> J["Loss and optimizer"]
    I --> J
    J --> E
    J --> F
```

## Code review

* Query response exclusion applies to observed values and every node's KNN
  fallback, including duplicate roots, non-FIT roots, and arbitrary withheld
  sets. Fixed packs are used only without hidden or replacement values.
* Element/context modality encoders use row-wise LayerNorm and no stochastic
  operations, so sharing their calculation does not change batch statistics or
  consume training RNG. Learned embeddings are recomputed after each update.
* The relation index is part of the segmented-softmax destination. Distinct
  relations cannot mix attention denominators. Cross-type gates remain outside
  softmax, preserving singleton-edge amplitude effects.
* Relations permanently absent from a layer keep `grad=None`. Replacing that
  with a zero gradient would incorrectly activate AdamW decay. Region-only
  incoming relations are absent from the gene-root second layer.
* Attribution probes retain the reviewed message/logit tensors through the
  reference operator for their captured chunk. Ordinary execution uses the
  vectorized operator. Contribution gradients remain excluded from attribution.
* A fixed descriptor records its chunk size and rejects incompatible reuse.
  Regulatory asset checksums and source hashes bind the training preflight to
  the tested implementation.
* The resident operator implements the complete reviewed relation set. A later
  guard rejects changing `core.active`, directing relation-disable ablations to
  reference execution rather than silently ignoring that mask. This guard was
  added after the confirmation run was dispatched; it does not alter its
  all-relations-active calculation.

## Validation before training

Four focused synthetic parity tests cover graph/seed equality, poisoning excluded
donors, relation outputs and gradients, and full-model evidence sharing for both
the ordinary and flattened regulatory arms. They passed locally and on L4.
An additional local guard test checks rejection of unsupported relation masks.

The L4 gate loads the trained distillation-on checkpoint with strict state-dict
matching. It compares all objective terms, every trainable parameter gradient
(including unused status), query vectors, FIT/TUNE/HOLD prediction arrays and
TUNE/HOLD PD. Root/withheld donor poisoning is also checked on the real topology.
Comparison tolerances are explicit in `tools/verify_regulatory_resident.py`.

The retained implementation's initial L4 probe measured:

| Quantity | Reference | Resident |
| --- | ---: | ---: |
| Median full objective/backward/optimizer step, 3 measured steps | 4.2382 s | 2.8211 s |
| Peak allocated device memory in benchmark process | 4.2370 GB | 12.0082 GB |
| TUNE PD, same trained checkpoint | 0.6623397739 | 0.6623397737 |
| HOLD PD, same trained checkpoint | 0.6181879518 | 0.6181879512 |

Maximum query difference was 5.96e-8; maximum parameter-gradient difference was
1.54e-8. The benchmark includes a warmup excluded from its median; it is a short
same-device comparison, not a long throughput study. Peak memory includes the
verification process's reference and resident context assets.

An additional compact per-relation node-gather implementation preserved parity
but took 8.8926 s per step and allocated 14.6558 GB in this deterministic execution
regime. It was rejected before training. The measured regression is recorded in
`benchmark_rejected_compaction.json`; its precise kernel-level cause was not
isolated. The retained dense batched projection implementation avoids those
additional indexed activation gathers.

## Training replays

Code revision: `ebc6104` on `perf/regulatory-gpu-resident-20260930`.
Distillation-on confirmation run: `36677515081`. The queued distillation-off
replay `36677517624` was cancelled after the completed original comparison and
near-identical refactored training trajectory supplied sufficient evidence;
repeating both full runs was unnecessary for this execution refactor. The on
workflow reran tests and the L4 verification gate on its checked-out code,
then completed the same 16-epoch recipe at seed 123460. All workflow steps,
including remote archival and GitHub artifact upload, succeeded.

| Full training confirmation | Original | Resident |
| --- | ---: | ---: |
| TUNE PD | 0.6623397739 | 0.6623397247 |
| HOLD PD | 0.6181879518 | 0.6181879329 |
| Training/result runtime | 1,018.50 s | 659.06 s |
| Peak allocated GPU memory | Not recorded in original result | 12.0432 GB |

Runtime decreased by 35.29% (1.545x speedup); median resident training epoch was
40.25 seconds. Shared initialization and the complete training RNG/input-stream
hashes match exactly. The maximum absolute epoch-averaged loss difference was
2.82e-8. Final TUNE and HOLD differences were -4.92e-8 and -1.89e-8 respectively.
The corresponding saved receipts are `confirmation_summary.json`,
`resident_distill_1.json`, `resident_history_distill_1.json`,
`workflow_verification.json`, and `resident_cloud_results.ref.json`.

HOLD is a development measurement in this project. These are single-seed
execution replays; tiny accumulated floating-point differences after retraining
should not be presented as a model-quality improvement.
