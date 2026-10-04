# Heterogeneous implementation review, first checkpoint

Base:8da61b7175de6b65db4b57557da3e2e55752aeab. This is an implementation checkpoint, not permission to launch; statistical input pins and the final performance review remain pending.

Independent architecture review read every line and relevant loader, retrieval, metrics, seed, uncertainty and persistence callers. Reviewed model804d9ac65cf227ab16b7ec1180b9546b743caab722da236b709eff5c8c31ea02, panelb452aced53dda962cc1d2011b93005bbfa3e2d467d5202f3083e21dc3c2cb3fd, workflowb2b682723e8b092cbfe80af7e680d4a215b0155dd7b5763a7277db4bc3dfb701. Verdict: Approve with one nonblocking P3 diagnostic correction, conditional on final input-pin check before execution.

P3: cosine diagnostics subtracted row count despite legitimate zero-norm target projections. All-zero inputs reported negative cosine. The working checkpoint repairs the diagonal subtraction to actual normalized squared norms and adds an all-zero fixture; final review will verify those changed lines. Trained GenePT sensitivity and relation-gate diagnostics were also added to distinguish a connected synthetic fixture from actual learned conditioning.

No blocker found in graph direction, GATv2 conditioning, relation masking, straight-through gradient connectivity, checkpoint noise reuse, matched-control gene-space losses, donor indexing, common initialization, TUNE selection, or replay. Mac CPU model and loss selftests passed, including missing/isolated nodes, indirect gradients, semantic/relation query conditioning, hard-forward masks, unchanged sampler RNG through backward, exact state-dict replay, shift invariance and empty auxiliary sets.

User subsequently requested GPU residency and vectorization review. Before execution, prepare validated graph indices once on the GPU and examine the cardinality scale of the sparse straight-through surrogate. These are pending final-review changes; the first reviewed implementation is preserved in this commit and has not trained any model.
