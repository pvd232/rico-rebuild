# Incumbent-matched identity experiment and broader AlphaGenome recovery

The production default remains the recovered clean asymmetric Hopfield: canonical HOLD
PD 0.5711695111111512; three-seed mean 0.5706092076082351. Its checkpoint, clean
PPI/GRN, step-1500 state, shared MIL artifacts and release tag are not modified.

## Latest outcome and qualification

All **33 fits completed and HOLD was scored**. The recovered baseline remains the
mean-TUNE winner. Canonical / three-seed mean HOLD: baseline 0.571169511 / 0.570609208;
clean-identity-plus-graph input 0.569001843 / 0.567760728; highest-TUNE wholly new
identity, union attention depth 4, 0.512583745 / 0.515385488. Full results are in
[the score table](hopfield_matched_txpert_scores.md).

**The new graph models are not approved.** Actions training completed, but strict
fresh-process prediction regeneration failed for attention graph models. Sparse
reductions varied numerically. Enabling deterministic inference stabilized repeats
in one process but did not establish cross-process bitwise identity. The largest
measured HOLD-PD change in a frozen-checkpoint numeric recheck was 0.000015714;
the same baseline won, and all six incumbent predictions remained bitwise exact.
No tolerances were relaxed, original predictions were not replaced, and no new
weights, policy or seed was selected during these checks. This is a numerical
reproduction limitation, not a hidden new training result.

The **scored, unapproved research record** is pinned in Viper Cloud at revision
`15cdb1cfc0368661695897d2e55ddbb8ef68193ad73d009319f42e373bfa0e42` (248 hash-verified
files), including original checkpoints/predictions, scoring, numerical diagnostics
and failed verification logs. Byte verification is not reported as full numerical
verification. The production 0.571169511 checkpoint remains unchanged.

AlphaGenome extraction run 36164257929 is currently **cancelled on attempt 2**.
Its saved work includes **109 source windows, 436 hash-verified modality chunks,
and 405 context-gene feature rows**. It has not produced the complete 16,358-gene
bundle or its fitted PCA. An earlier pause prioritized the matched comparison. The later reservation policy
recorded in commit `5460e69` explicitly cancelled the resumed extraction and prohibits
this campaign from using the second L4. Its workflows now require the original
`mantra-rico-l4` with no fallback and manual dispatch for source preparation. The
extraction entry point enforces that restriction and uses the original runner’s
pinned prepared-data location. The corrected workflow was subsequently manually dispatched as **36168565457**
on the original runner only, at commit `41f2f30`. It remains separate from the
completed matched-model experiment. Saved earlier work remains preserved; complete
feature-bank construction is not claimed.

## Executed comparison

Actions run **36162331548**, source commit `de28e4212194a8f59a81bb0f903ec899dd044837`,
trains **11 identities x 3 fixed seeds = 33 fits**. It retains the incumbent
coefficient-neighborhood KL, teacher/training temperatures .043/.041, full-batch
180-update search, fused AdamW lr .0002 and decay .001, clip 5, evaluation cadence,
response-key scale .2, donor values, predicted shift and original retrieval-policy grid.
Each identity is used in both query and donor identity blocks. Responses remain
available only in FIT keys. There is one predictor and no output ensemble.

The first three baseline fits reproduced all selected encoder weights, policies
and six prediction matrices exactly. The first Actions attempt was cancelled after
20 completed fits; its log records cancellation, not a Python exception. The reason
for the first cancellation is not established by that log; the later AG cancellation
is explicitly recorded by the reserved-runner policy. Attempt 2 resumes saved fits;
it does not retrain those 20. AlphaGenome extraction was temporarily stopped and
requeued behind this comparison so a CPU/network extraction job would not occupy
the GPU runner ahead of the smaller corrective experiment.

The first corrective stage is AG-off, isolating representation learning under the
recovered recipe. Configuration ranking uses mean TUNE over seeds 123457/8/9.
All predictions and the TUNE ranking are saved before this run opens HOLD truth.
A fresh process then replays every model before Viper Cloud publication.

## Specific TxPert mechanisms

The uploaded TxPert v1 Appendix A (pages 22-25) motivates three explicit alternatives:
node-dependent attention over separately encoded graph channels (GAT-Hybrid),
attention on a deduplicated union with multi-hot edge-source provenance, and
learnable initial node states trained through graph message passing. The paper's
section 2.6 also compares four-layer with single-layer propagation under edge removal.

The implemented identities are baseline, fusion-only, typed mean depth 2, GAT-Hybrid
style depth 4, provenance-aware union attention at depths 2 and 4, union plus sparse
shortcuts, shortcut union with learned node tables, features plus tables, a node-rewired
control, and a clean-identity residual-input variant. All return one identity for the
same downstream Hopfield. The shortcuts are two deterministic random undirected
permutation cycles, not experimentally supported biochemical edges or a certified
expander. Node tables are transductive over the known external graph: unseen response
labels remain prohibited, and no claim of generalization to entirely new node IDs is made.

This is an adaptation of graph operators, not a complete reproduction of TxPert.
It does not claim to have TxPert's proprietary PxMap/TxMap graphs, does not introduce
its basal-state decoder, and does not replace our recovered KL objective with its MSE.
The GAT-MultiLayer supra-adjacency variant is not implemented in this comparison.

## Actual broader AlphaGenome source

The prior 11.1% coverage described the loaded 2,057-row cache, not all available data.
HF dataset `pvd232/MANTRA` at immutable revision
`f22639591e5df74df8affd9e477ca85e805fdea4` contains
`alphagenome/gears5k_k562_1mb_raw_5k/AG_1MB_K562_GEARS5K_5K_COMBINED_RAW.zarr`.
Its source metadata describe 5,000 gene-centered windows: 4,997 standard 1Mb windows
and three padded shorter windows. TF ChIP has shape 5000 x 8192 x 306; histone ChIP
has 10 tracks, ATAC 1, and RNA-seq 5. The four requested modalities total 54.77 GB
of compressed source chunks. Extraction streams them rather than filling local disk.

A 1Mb track contains signal at other genes in the interval, not just its named anchor.
Using the pinned HGNC mapping and Google's GENCODE v46 reference, full +/-8192bp TSS
regions fit inside standard archived windows for **16,358 / 18,455 context genes
(88.64%)**. This is measured coordinate coverage; it is not yet a claim that every
raw chunk has been downloaded and verified. The remaining 2,097 comprise 2,005
outside stored windows and 92 without a unique primary-coordinate mapping under
this rule. Named-anchor union alone would cover only 6,166 context genes.

Four raw modality chunks from one source window were downloaded, checked against
HF LFS hashes, decoded, and checked for finite values. That window supports 28
context-gene regions. The real extraction smoke additionally passed on a separate
window. The plan excludes padded windows. Gene-level TSS definitions remain an
explicit choice: 4,944 of 4,980 comparable archived anchors matched the new reference
exactly; no silent coordinate reconciliation was performed.

Actions **36164257929** executes the resumable complete extraction from 4,940 source
windows. It produces 16 positional 1kb summaries per track, with genomic overlap
weighting for 128bp bins and reversed positional order for negative-strand genes.
Original modality/track index ordering is retained; named TF assignments are not
invented from the 306-channel dimension. Missing genes keep masks, not fabricated
profiles. FIT-only log1p/scaling/PCA produces a separately versioned graph feature
bundle. It does not splice 1Mb-context outputs into the prior 16kb-context cache.
No new AlphaGenome API predictions are requested by this workflow.

The source plan, coverage audit and raw-sample checks are already pinned in Viper Cloud,
`pvd232/rico_rebuild`, revision
`77dd5d8b3d0a02eec28db87cfd8e46e1917bb5a619ca79ab9512c6e9919b4505` (8 verified files).
This is source-plan provenance, not the completed feature-bank publication.
The complete extraction will publish its matrices, PCA transforms and per-source
verification receipts separately. Additional archived windows or a separately
permission-checked/versioned Google backfill would be needed for remaining coverage.

Evidence: `provenance/alphagenome_context_recovery/` and
`provenance/hopfield_matched_txpert/progress_at_indexing.json`. The latter is a
point-in-time receipt, not a live status page or a final result.
