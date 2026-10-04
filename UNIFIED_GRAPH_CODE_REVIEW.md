# Explicit first-pass code review

Reviewed after the initial implementation and before training. Reviewer: implementing agent (self-review; no independent reviewer claimed).

Scope: annotation/PPI compiler, complete student biological-input replacement, typed prior state updates inside ResponseContextEncoder, existing response context, retrieval dimensions, teacher boundary, stopping, artifact publication and full-data gate.

| Finding | Resolution |
|---|---|
| PPI columns were initially interpreted as external partner IDs. | Audited build_ppi_union: six adjacency blocks on the same 2,057-gene axis plus 18 attributes. The 12,360 columns are not 12,360 partners. Preserve all source-recorded target-axis edges and all attributes. |
| PPI entries are weighted, not binary. | Preserve source-specific weights and destination normalization, with explicit source relation names. Shared endpoint pairs across sources retain source attribution; no extra untyped duplicate PPI relation. |
| Legacy interaction response edges would duplicate the new PPI input path. | Disable the old compiled interaction channel and freeze its operators. PPI evidence now enters the biological graph. Existing non-interaction regulatory/region response channels remain active. |
| Fixed template seeds and noise statistics could retain Family64. | Rebuild every numerical proxy from fixed raw-annotation similarity, refresh FIT template seeds inside the unified context, replace all student features with Z, and derive detached FIT noise scale from Z. |
| The 64-wide arm changes metric dimensions. | Use a width-aware student and 128+d metric; objective already normalizes by actual metric width. No Family/PPI block-balancing parameter remains. |
| Shared annotation nodes could carry hidden responses. | Biological graph forward accepts only fixed graph inputs and region encodings. Response observations remain in the separately masked response channel. |
| Recomputing all gene projections for every response pack wastes GPU work. | Cache the differentiable d-to-64 projection once per objective/evaluation context. |
| Repeated CUDA evaluations drifted (~2e-7); enabled sparse invariant checking then caught unsorted CSR column indices after SciPy row normalization. | Sort CSR indices after normalization, validate invariants, and materialize adjacency matrices densely on the GPU for deterministic matrix multiplication; keep compact CSR in prepared inputs/checkpoints. Exact invariance gates remain required. |
| Checkpoint replay could omit graph provenance. | Tensor-only prepared dependency contains typed CSR edges, node axes, term IDs, attributes, proxy similarities and source hashes; selected model stores it. Strict reload is a required gate. |

Required bounded CUDA evidence: full 128-query objective/backward, nonzero annotation/PPI/regulatory gradients, optimizer coverage, exact prediction invariance to NaN-poisoned old Family64 and Interaction112, exact masked-query invariance to poisoned hidden responses, fixed decoder basis and strict checkpoint replay. Results are in each arm's cuda_gate.json. A gate failure blocks training.

Interpretation limits: teacher and control retain their baseline inputs; this is complete student-side replacement. Both widths share graph/data/training settings, but parameter counts differ. Source-attributed physical relations can connect the same genes through different evidence sources. New dense transformations are d-wide throughout biological propagation; no hidden 64-wide biological bottleneck in d=176. The existing response channel remains 64-wide. Native VIPER execution/independent confirmation are not claimed; cloud publication is deferred until scores are saved and printed.
