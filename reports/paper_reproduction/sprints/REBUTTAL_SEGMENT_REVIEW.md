# First author-rebuttal reconstruction segment

Base: 5fd750d4307b7082c9e98abb84d95258d239e61d. This review covers rebuttal_source/{data,model,train}.py, its tests and adapert-rebuttal-segment.yml. The inherited selector, prediction aggregation, native data and released GAT forward were read as dependencies. This is self-review, not independent certification.

## Sources and scope

The public qkrdmsghk profile names Yinhua Piao. Searching that account's repositories led to qkrdmsghk/rebuttal, master branch; pinned index.html at 9a258f83a3a5c11a2cb9742b1bb025e2df4a346d is titled Rebuttal — Supplementary Materials. Lines 757–768 describe four-layer GATv2 skip-cat, continuous learned-identity + Linear(3072→128) node semantics, weighted context pooling, and basal/context/semantic decoder conditioning. This is not released AdaPert training code. The supplied AdaPert.pdf is the earlier v1 paper, not that rebuttal.

The first run is ONLY global scope, from scratch, seed1. It uses the native fixed K562 split (733 treated FIT genes plus controls, 82 validation, 272 test; 5000 expression outputs). No test score is computed in this segment. Full STRING top10 construction records its actual node/edge counts, not an asserted match to the author's 18216 nodes. Exact-symbol Model3 coverage is measured. Restricting node semantics to the GEARS axis is an explicit reconstruction interpretation, not supplied author mapping.

Unresolved settings are fixed before launch: global categorical scores, Gumbel temperature1, strict threshold .1, probability-weighted sum WITHOUT renormalization, categorical straight-through threshold derivative, empty-context alignment omitted, raw3072 semantic decoder input, gene-mean MSE, .01 gene-summed non-DEG Huber, .1 alignment. The related PertVCFM loader supports the archive-member mapping/raw decoder input; it is not verified AdaPert code. No claim of recovered complete author recipe follows from these choices.

## Review findings and repairs

1. The initial draft evaluated and stepped its scheduler at arbitrary interruption boundaries. Repaired: scientific validation occurs at step0/every512 only; arbitrary segment endings save state without adding validation or scheduler events. Loss totals/counts persist across a partial interval. Unit fixture tests the boundary rule.
2. The initial draft saved only at evaluation boundaries and had no graceful stop handling. Repaired: checkpoint every128 steps and at segment end, with SIGTERM deferred to the end of the current update. last.pt owns model, optimizer, scheduler, partial epoch order/offset, best model, history and every RNG stream. The actual snapshot/restore fixture reproduces the next CPU AdamW step exactly.
3. Cached graph/semantic inputs must not silently reuse changed source bytes. Cache reuse now checks raw-source and archive hashes; model identity binds cache bytes and all in-scope predictor/training source hashes. Source changes reject resume rather than overwrite prior evidence.
4. Inspected the released GAT: it CALLS pert_embeddings on all node indices. The semantic wrapper therefore adds its projection exactly once per forward and retains the original learned embedding as registered parameters. Missing vectors contribute zero. CPU fixtures verify live projection gradients and missing rows; actual GAT forward/backward fixtures run on the L4 before training.

## Launch verdict and limits

Approve for one exploratory segment after the runner's six tests pass. Four local CPU tests passed; two actual-GAT tests were skipped locally because PyG is absent and are mandatory on the configured L4 runtime. This is not numerical reproduction evidence. Preserve the existing RICO environment, original failed checkpoints and cancelled long jobs.

One launch executes at most1024 additional updates or400 seconds including loading, whichever ends first. Checkpoints retain progress for reviewed continuation; no loop launches another segment. Workflow limit10minutes, external510-second graceful termination plus30-second kill guard. GPU process guard and shared lock prohibit competing work. Primary checkpoint metric is fixed-seed MC16 native global-control validation gene PD; deterministic/batch-matched results and query-shuffled MC16 are separately named diagnostics. No production promotion or RICO .620 success claim.
