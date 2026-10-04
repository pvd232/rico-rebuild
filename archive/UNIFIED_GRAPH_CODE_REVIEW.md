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

## Post-launch review of the pinned first attempt

Reviewed the actual prepared tensors and training path without changing the launched experiment. The source normalization uses max(1, weighted degree); 25 of 1,090 ComPPI destination rows consequently retain a weight sum below one (minimum 0.77). This is a bounded weak-evidence attenuation, documented explicitly rather than described as unit normalization for every row. No graph or hyperparameter changes were made in response to scores.

Confirmed that both complete CUDA gates passed on launch commit b52d4cc8da051170a3da6058a4300cd943da897e, including exact poisoned-input and hidden-response invariance and strict replay. Biological widths are maintained through all three rounds. Query response states remain 64-wide. The width comparison changes trainable parameter count and optimization as well as representation width; it cannot by itself establish that compression is harmless in general.

## Completed-run checkpoint review

Both selected saved checkpoints were inspected after training. Width176 has student weight [256,176], annotation state [6757,176], biological-to-response weight [64,176], and metric [304,304]. Width64 has [256,64], [6757,64], [64,64], and [192,192], respectively. Neither contains the legacy Family/PPI balancing parameter. Selected epochs and scores equal the maxima of each recorded TUNE curve. Both runners strictly reloaded the selected model before computing HOLD, and both matched all 34 available baseline teacher epochs exactly. Both completed the deferred artifact publication and verification successfully.

This was an implementation self-review, not an independent review. No unresolved blocking implementation issue was found. Both models regress against the promoted baseline on TUNE and HOLD; no baseline promotion is justified. The similar widths do not establish a universal dimensionality result, and the replacement changes supervision, input paths and optimization, so the performance loss cannot be attributed solely to graph message passing.
