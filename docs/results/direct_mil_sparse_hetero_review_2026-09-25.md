# Heterogeneous sparse-context implementation — final independent review

**Verdict: Approve. No open implementation findings.** This approves the source implementation for the declared nine-fit experiment. It does not approve a predictive result, publication claim, or production promotion. GPU execution, memory use and fresh-process prediction replay remain runtime checks in the reviewed workflow.

## Review boundary

Original base: `8da61b7175de6b65db4b57557da3e2e55752aeab`. First completed review checkpoint: `ab29269f594d5794427c6b385072e68b14aca417`; its receipt remains `direct_mil_sparse_hetero_review_pass1_2026-09-25.md`. The initial independent pass inspected every implementation line and relevant callers. This completed pass re-read the final implementation and every changed hunk, including prepared topology, the revised gradient estimator, vectorized losses, diagnostics, source pins and execution protocol.

| Reviewed file | Final SHA256 |
| --- | --- |
| `src/rico/experiments/direct_mil_sparse_hetero_model.py` | `0b03b92cbc7760329e96645ef423311b4d2197c836374fedd1169c4b50edd007` |
| `src/rico/experiments/direct_mil_sparse_hetero_panel.py` | `5821c20cec7d87406af98eb747b5004a611102fb4bbc56be105eaae74a000f46` |
| `.github/workflows/direct-mil-sparse-hetero-panel.yml` | `b2b682723e8b092cbfe80af7e680d4a215b0155dd7b5763a7277db4bc3dfb701` |
| Shared control/stack loader | `356be4720c87894b39bf1ad12e822bdd068cf961dee63561f8e5ccafe1e142b8` |
| Separately reviewed DEG builder | `5e968c5a8324baf63bf4be77ff3535575f3b921431b0455d70708f02b69fbb38` |

Callers inspected include the control loader's identity and source checks, the original panel's retrieval logits, incoming adjacency validation, row Pearson metrics, deterministic seed setup, paired uncertainty calculation, and restore/publish functions. Approval applies to these exact candidate source bytes; changing them requires another review boundary.

## Input and loss invariants

The panel's actual DEG pins agree with both the extraction metadata and the dedicated-runner verification receipt: `deg_assets.npz` is `b25a1777527124eb4148558c5f5632b60d631ccf9d6a2275d41f5694eeb7bef4`; runner `metadata.json` is `e2406d1463cdeb71963c9cf7e178fbf0ce898c57c9767bed0ecc0e391895032a`. This pass checked the supplied receipts, not the multi-gigabyte source-cell files independently. The separate statistical review and runner receipt supply that evidence. The loader independently requires both file hashes and checks perturbation axes, gene axes, matched means, counts, dimensions and a finite positive Huber delta before training.

The documented artifact contains 1,427 FIT perturbations, 5,000 response genes and 197,151 FIT cells; TUNE/HOLD response rows used for statistical construction are zero. Huber delta is `0.03622370638350255`. The unadjusted cell-level t-test and its independence limitations are explicit training-label choices, not an exact reconstruction of AdaPert's unspecified test or a biological replication claim.

The same raw external features, graph, GenePT query, predicted Control64, teacher keys, coefficient memory, decoder and additive correction feed all three arms. No direct Family64 student input or Family64 identity cosine survives. Remaining Family64 dependence through the teacher, Control64 and correction is disclosed. Binary annotations stay bounded; continuous blocks use FIT centering and one block RMS, avoiding per-coordinate amplification. Graph/context nodes outside FIT may receive gradients through allowed external-feature paths.

Non-DEG Huber acts on decoded matched-control coefficients, without the separate global-control shift. Signed DEG targets use matched means and a bias-free projection. The vectorized valid-row mask excludes zero-target rows from alignment and clamps an empty denominator, preserving the previous finite empty-set behavior. Auxiliary losses are isolated to `sparse_adapert`. FIT retrieval masks the corresponding donor while preserving aligned donor, query and memory orders.

## Encoder and selector invariants

GATv2 mixes source and destination representations before its nonlinearity and normalizes incoming edges independently by head. The relation gate likewise mixes the receiving node and relation message before scoring. Missing relations receive zero mass; all-isolated nodes retain their finite normalized residual path.

`PreparedEdges` validates endpoint ranges, binary weights and duplicate directed edges once. Boolean indexing owns separate source/destination tensors; a raw input mutation cannot silently modify the prepared topology. Forward checks node count and device and reuses the prepared arrays. No pointer-based cache or checkpoint-hidden graph state is introduced.

Sparse forward weights remain exactly binary, with strict `p > 1/N` threshold and deterministic argmax fallback. The now-frozen estimator is `hard + K.detach() * (p - p.detach())`: forward selected-node sums are unchanged, while the selector derivative is exactly K times the softmax derivative at fixed cardinality. This is an explicit training-estimator change, not merely a performance optimization or an asserted paper default. Direct selected-value gradients remain unchanged. Gumbel draws occur outside checkpoint closures on a dedicated generator; backward recomputation reuses those draws. Evaluation is noise-free. Both dense and sparse outputs use the same pooling normalization.

## Findings closed and observers

The first pass's P3 diagnostic error is fixed: pairwise cosine subtracts actual normalized squared norms rather than row count. Exact-zero projection rows therefore contribute zero, and the all-zero fixture now expects zero cosine. Zero-norm row counts are recorded.

Trained semantic sensitivity now cyclically permutes GenePT with encoded graph vectors held fixed and records probability/context changes. Per-layer relation weights and inactive mass are recorded. Actual selector gradient norms and selection counts make the chosen surrogate observable.

Regression observers cover prepared/raw topology equality, ownership under raw-index mutation, node-count rejection, isolated residual gradients, missing feature inertness, indirect context-node gradients, noncancelling node/message and GenePT conditioning, exact threshold/fallback behavior, the K=2 gradient ratio, sampler RNG preservation through checkpoint backward, strict state-dict replay, matched-reference shift invariance and empty auxiliary sets. Both final Python files compile. Approval rests on the complete source/caller review and these concrete invariants, not on passing fixtures alone.

## Performance, selection and execution invariants

Static feature blocks, prepared graph indices, active masks, text/control inputs, memory, decoder and compact DEG supervision reside on the GPU for training. Incoming attention, aggregation and response losses are vectorized. Semantic query chunks and non-reentrant checkpointing bound retained activations. Routine loss/count/gradient diagnostics stay on device until the epoch boundary; deliberate finite-loss and gradient safety checks still synchronize. The panel does not ingest source-cell files per fit or repeatedly sort graph edges per step. These are inspected code properties, not an unmeasured runtime guarantee.

All arms use the same initialization and dropout RNG for each paired seed, with an independent sampling generator. Exactly three arms and three seeds run, with checkpoints at epochs 8, 16 and 32. Mean TUNE chooses each arm's epoch; the declared paired-seed eligibility rule chooses among arms. The TUNE freeze is written before HOLD labels are accessed. HOLD remains a developmental surface and is not promoted to an independent test.

The workflow checks out the dispatched Git SHA on the dedicated L4, executes the panel, then replays all nine selected checkpoints in a fresh process before publishing. Replay checks axes and every saved prediction field at maximum absolute tolerance `1e-5`, after verifying manifest hashes. Reviewed source and statistical inputs are copied into the published result. The final reviewed source and this receipt should be committed before dispatch; runtime failure must not be reported as a completed or approved result.
