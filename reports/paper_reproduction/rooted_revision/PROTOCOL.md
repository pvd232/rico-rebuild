# Rooted candidate-scope revision — 26 September 2026

Parent implementation: 3ffd31672d3ca4aca2b112c471cee37128214bd5. User explicitly requests revising the unsuccessful implementation. The first global-scope segment (Actions 36277453017) completed 1024 updates, not a full epoch: MC16 native global-control validation PD 0.2188533304, deterministic PD 0.2102213507, and all 82 deterministic contexts empty. This is evidence of an inactive deterministic graph-context path, not convergence or failure of the published method.

## One-change experiment

Activate the existing `RebuttalModel(scope='rooted')` implementation instead of global scope. Each query is normalized over the target gene and its top-10 incoming STRING neighbors, using the cached input-only candidate indices. The full graph is still encoded by the same four-layer GAT. Only selection scope changes; no graph edges, semantic vectors, parameter shapes, loss reductions, optimizer, seed, batch ordering, threshold, temperature or prediction metric change. This is a revision of execution configuration, not newly recovered AdaPert code.

Threshold remains strict probability >0.1 and weights remain unnormalized selected probabilities. For global normalized scores this permits at most nine selected nodes and can select none. Locality removes competition against 18,382 unrelated candidates but does NOT mathematically guarantee nonempty context: a uniform 11-candidate distribution is also below0.1. Missing graph targets retain empty contexts. No top-one fallback, forced root, altered loss weight or threshold relaxation is hidden.

Run a fresh matched 1024-update pilot, seed1, same initial model construction and separate RNG streams. Reuse all source-bound native inputs; do not restart or overwrite the global pilot. Compare step0,512,1024 where reached. Primary metric is the same fixed-seed16-draw native global-control validation gene Pearson Delta. Also record deterministic scores, empty fraction, selected-node counts, context variance and cyclic-query-permuted MC16. Context activity alone is not predictive success, and a cyclic permutation of rooted queries also changes their eligible neighborhoods.

No native TEST labels or RICO scoring; no production promotion. Native validation has82 perturbations and5000 expression outputs. Existing global checkpoint stays immutable. A segment runs at most1024 updates/400seconds including loading and saves optimizer/RNG/partial epoch state. No automatic run chain. If the time guard stops before1024, compare only matched recorded steps and state the unequal training budget; do not label the last recorded score a terminal score at an unevaluated step.

## Source boundary

Attached AdaPert v1 explicitly normalizes globally in Eqs11–12 (page5) and discusses localized contexts in Section3.3/AppendixA.2. The later author rebuttal describes scoring neighbors and attention-weighted pooling, but does not establish this exact normalization scope. The rooted pilot tests that unresolved interpretation; neither a gain nor a loss validates it as the authors' executable method. It is not an exact paper reproduction claim.

## Focused code self-review

Inspected RebuttalModel.components, cached candidates construction, inherited forward/decode, prediction group aggregation, and the segmented training loop. Rooted scores are softmaxed across the eligible candidate axis; invalid padding is masked; the all-invalid numerical dummy is removed before pooling. Gumbel noise is generated on the full node axis before gathering so original node identity, query coupling and selector RNG consumption remain coherent. The learned node-semantic embedding is still injected before each GAT forward; no extra layer or bypass is added by changing scope. Row order/dropout streams are unchanged by scope. All learning uses FIT only.

Four new focused tests passed locally: normalization axis, exclusion of noncandidate nodes/control behavior, finite nonzero scorer gradients, and the explicit uniform11 empty-context counterexample. Existing actual-GAT tests must pass on the L4. This is self-review of a configuration change and its reused code, not independent certification or a convergence claim.

## Execution record

Rooted pilot dispatched as Actions36277920530, sourcec06c1107fb3b1958ae10d3a8c54a2e9dc4c96065. It waits behind an already-active second attempt of the original global workflow; that process is left untouched. The paired comparison uses immutable global segment0–1024, not its subsequently continued weights. Input-only coverage inspection found4/82validation roots absent from STRING (ACTB,HARS,POLR1C,RPS7), and32/733FIT roots absent. They remain in evaluation with explicit empty graph context and their available semantic decoder input; no alias fabrication or label filtering.

A separate workflow reliability repair adds run-attempt numbers to future log/artifact names. Re-running a workflow previously reused the log path and an immutable artifact name; this could overwrite logs and fail publication after successful training. The repair changes neither training code nor this already-pinned pilot. Previously overwritten log bytes are not claimed restored.

The prior workflow had a push trigger on its own YAML. Editing log names inadvertently queued run36278072673 (push at9df24f1). It was cancelled while pending, before GPU work. The workflow is now dispatch-only with an explicit event guard; future documentation/infrastructure commits cannot silently enqueue a training continuation. The intended rooted pilot36277920530 remains untouched.
