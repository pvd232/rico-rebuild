# Intervention model review

Final verdict: **Approve** the repaired model for the bounded experiment, with CUDA self-test and real-workload execution still required. Pass 1 was **Request changes** for the objective-parity defect below and was preserved in commit `34eef3a` before repair.

Reviewed candidate: `direct_mil_intervention_model.py`, SHA-256 `e884775592575a95e23baad8ec4f92504de076e6eead580381673f0c667bda8f`, all 251 lines. Baseline repository revision supplied by the author is `c27a96e8d02ec67e6839ddbba59b3bf51f47ff54`. Review is independent, under the user's requested `code-review` skill. The skill and its literature reference were read. Scope includes the model, sparse relation operations, full-FIT objective, exact two-stage gradient cache, and embedded self-test. The experiment harness/workflow and GPU execution are not yet reviewed.

Repaired and approved candidate: SHA-256 `cf7c639c1986459c88360c0529227675b1d352403b1fe76ecd440ea7042c5091`, 263 lines. All changed definitions and their surrounding context were reread. Harness/workflow now have their own completed review receipt.

Intent: compare early and late intervention placement while retaining fixed teacher keys, all FIT donors, the existing scorer and coefficient objective, predicted Control64, and fixed response memory/decoder. Both arms retain a shared graph-informed basal context. The early signal changes transmitted values under basal attention kernels; the late signal is inserted after propagation. Control64 conditions intervention construction, readout and the student, not the shared basal attention kernels.

## Finding

**P2, blocking — coefficient correlation changes the frozen objective near degenerate rows.**

Location: `direct_mil_intervention_model.py:142`, `objective`.

Invariant: the new representation must be trained by the existing coefficient-MSE plus 0.2 coefficient-correlation loss plus teacher-query cosine loss. The existing `direct_mil_1500_clean_recovery.rowcorr_t` divides the centered dot product by the product of row norms clamped to `1e-8`. The candidate instead calls `F.cosine_similarity`, which clamps the two norms individually.

Counterexample: two identical, centered rows `[1e-5, -1e-5]` have dot product `2e-10`. The existing formula yields correlation `0.02` after denominator clipping; the candidate cosine yields approximately `1`. Therefore a low-variance prediction can receive a materially different loss and gradient despite finite inputs.

Smallest repair: replace the centered cosine call with `(a*b).sum(1) / (a.norm(dim=1)*b.norm(dim=1)).clamp_min(1e-8)`, followed by the existing mean and `1-` operation, or call the existing function. Add a focused parity observer covering ordinary rows, zero rows and the small centered counterexample. Reinspect the exact repaired snapshot and rerun the cache-equivalence observer.

**Closed in pass 2.** The repaired `row_correlation` helper implements exactly the original denominator and is called by `objective`. The focused small-row observer calls that same helper and asserts correlation `0.02`; ordinary inputs are exercised by the paired gradient test. The scorer was also made operation-identical to frozen inference (`normalize(query) @ keys.T / .20`, then the auxiliary identity cosine term), preserving query/donor consistency. The self-test now enables deterministic algorithms and disables TF32 to match actual training. The author reran the final CPU test successfully: maximum direct-versus-cached clipped gradient errors `5.364418e-7` early and `5.960464e-8` late, zero loss difference, matching updated parameters, exact null identity, directed two-hop support and late message-off parity. The reviewer independently reran `py_compile` on the repaired snapshot. Zero-row behavior is directly defined by the clamped denominator and zero numerator; no separate new zero-row execution is claimed.

## Invariants checked

- Edges flow source to destination through sparse matrix indices `[dst, src]`; the prepared topology validates direction axes, multiplicity and self-edge removal upstream.
- Both arms share the basal graph and nonlinear sequence-conditioned readout. Late predictions retain basal graph context; they are not a graph-free comparator.
- Independent sigmoid relation gates can suppress all messages. Null intervention produces a zero latent signal and identity representation; this does not imply zero downstream retrieval prediction.
- All 1,427 donor identity embeddings participate in the same differentiable objective as query embeddings. FIT-local diagonal self-exclusion is retained.
- Cached embeddings are recomputed before any optimizer update. Query/student gradients are accumulated once; chunk gradients accumulate at every detached context boundary and then backpropagate jointly through the common graph. Ancestor and descendant context boundaries are included without an extra traversal or an omitted gradient route.
- The model has no dropout or stochastic sampling between cache and recomputation. Predicted controls use the global node indices corresponding to FIT-local memory order.
- Propagated transforms have no bias; nonlinear basal subtraction preserves the null signal. The message-off observer retains local normalization effects, allowing propagation contribution to be distinguished from early insertion alone.

## Mechanical evidence and limits

The author reports the CPU self-test passed on the Mac: maximum direct-versus-cached clipped gradient errors were `1.66893e-6` (early) and `5.96046e-8` (late); loss differences were zero and updated parameters matched. Null equality, directed two-hop support and exact late-arm message-off parity passed. This reviewer inspected the complete self-test and gradient paths; the CPU execution was performed by the author. GPU sparse backward and actual workload memory/runtime remain unverified.

The full-FIT optimizer performs one update per complete loss, unlike the previous minibatch training schedule. That is shared by both new arms but must be reported as a changed optimizer regime when comparing historical scores. Attention and relation gates depend on the basal graph, not the intervention, and must not be described as intervention-dependent kernels. An early advantage alone cannot prove useful propagation because local normalization also acts on the early signal; the saved-checkpoint message-off observer is needed for attribution.

No other actionable model defect found in either inspected snapshot. The repaired counterexample is rejected by the focused observer, and the repaired slice has been reread in context. Harness, checkpoint selection, feature-permutation diagnostics, replay and workflow are covered by the separate panel review. Actual L4 execution remains an execution gate.
