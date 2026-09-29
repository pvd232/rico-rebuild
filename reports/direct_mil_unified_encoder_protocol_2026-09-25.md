# Unified perturbation identity: pre-run protocol

The goal is to replace the separate Family64, PPI112, and appended response-graph pathways with one learned identity representation. The frozen teacher, FIT donor coefficient memory, gene decoder, control-shift predictor, perturbation split, and scorer remain fixed. This tests the student identity subsystem, not an entire new perturbation model.

## Literature correspondence

| Source | Mechanism used | Explicit adaptations and omissions |
|---|---|---|
| Supplied TxPert, arXiv:2505.14919v1, Appendix A pp. 22–23 | GAT-Hybrid: a GATv2 branch per relation, node-conditioned softmax over branch outputs, weighted fusion, final MLP | External node descriptors replace independently learned random gene embeddings. Relations are corrected PPI-union, repaired GRN, DepMap and GO. Our MIL head and objective replace TxPert's basal-state/decoder system. This is a GAT-Hybrid encoder adaptation, not Exphormer-MG or an exact TxPert replication. |
| Supplied graph design specification, sections 13–14 and Addendum A | Separate modality encoders, learned fusion, one identity contract, end-to-end student supervision | One-layer GATv2 replaces V1's mean aggregation to align the graph comparison with TxPert. The initial matched universe is the 2,057 targets; the proposed broader context universe is not claimed. |
| Supplied AdaPert, methods and Appendix A.3 | GenePT supplies fixed semantic gene descriptors | GenePT initializes node features here. AdaPert instead uses semantic conditioning for adaptive subgraph selection; its Gumbel selection is not implemented in this bounded panel. |
| Supplied STRAND, sections 3.1–3.5 | Motivation for regulatory sequence information and learned adaptation of frozen biological representations | STRAND uses locus masks, Borzoi/Flashzoi sequence tokens, query-to-sequence attention and conditional transport. AlphaGenome track summaries are not STRAND token embeddings, and none of those additional mechanisms is claimed. |

The source specification's filename says v0.5; its front matter says v0.4. The attached bytes, including Addendum A, define the reviewed source.

## One identity contract

External feature blocks are FIT-normalized and independently encoded; their learned fusion gives node descriptors. The graph arms apply GAT-Hybrid to these descriptors and emit one 128-dimensional identity `z`. The same `z` feeds the student query head and the query/FIT-donor identity cosine. There is no Family64 similarity bypass, PPI tail, or response-derived graph seed in the new encoders.

The scoring formula remains `5*cos(student(z_p), frozen_teacher_i) + 4*cos(z_p, z_i)`. Both terms train through the actual inference score; the FIT query is excluded as a donor. The loss remains coefficient MSE + 0.2 coefficient correlation loss + unit-weight teacher identity alignment. The aligned legacy control uses the same score and schedule with its original Family64 identity term. Frozen teacher and control-shift components retain their historical inputs.

## Bounded comparison

1. Aligned legacy control: original 176-dimensional input and Family64 cosine.
2. Raw-prior fusion MLP: gene-family, corrected PPI spectral, repaired GRN-PPR and CORUM descriptors, without supervised Family64.
3. GenePT fusion MLP.
4. GenePT + PPI GAT-Hybrid.
5. GenePT + multi-relation GAT-Hybrid.
6. Four-modality AlphaGenome fusion MLP.
7. Four-modality AlphaGenome + PPI GAT-Hybrid.
8. AlphaGenome + GenePT fusion + PPI GAT-Hybrid.
9. FIT-only PCA64 per AlphaGenome modality + PPI GAT-Hybrid, a direct compression comparator to arm 7.

The primary AlphaGenome arms preserve all 138,752 selected coordinates: RNA 5 track/strand channels × 16,384 positions; TF binding 306 × 128; histone marks 10 × 128; ATAC 1 × 16,384. Apply log1p to the nonnegative track values, then FIT-only feature normalization. Each modality has a learned full-vector 128→64 bottleneck after its first linear map; the graph receives their learned fusion. There is no fixed spatial pooling. For a clean comparator, fit 64-component PCA on these exact same normalized FIT features and apply the projection to all nodes. Save each projection and explained variance; do not additionally whiten its coordinates. Historical PCA caches are not used for this comparison because equality of their input preprocessing was not established.

All new arms use seeds 123460, 123461 and 123462, AdamW at the existing learning rate and weight decay, and a maximum of 32 epochs. Checkpoints are fixed at epochs 8, 16 and 32. The 8-epoch results provide the matched-duration comparison with earlier probes. The canonical artifact seed is always 123460; no seed is selected by performance.

Choose each arm's checkpoint by mean TUNE across the three seeds, then rank arms by that same mean. To replace the frozen original reference, a candidate must beat its mean TUNE and win in at least two of the three matched seeds. Retain the original if none qualifies. Write the complete selection before opening HOLD truth for this panel, then report every configuration's HOLD score. HOLD has already been observed repeatedly in development; this is not an independent test. Any later HOLD-based deployment veto must be labeled explicitly.

## Required checks

- Exact replay of the original baseline scoring path.
- Exact perturbation order, unique canonical identifiers, and finite feature arrays.
- Source hashes, feature preprocessing fit rows, per-modality coverage and missingness masks.
- Literal PPI/GRN edge provenance; derived descriptors must not be relabeled as physical edges.
- Directed GRN relations retain a documented message direction.
- One-relation and multi-relation graph arms share their implementation and feature dimensions.
- Nonzero task gradients through modality, graph and relation-fusion parameters when applicable.
- Saved per-perturbation predictions, representation spread, and a query-only score diagnostic that is not used to tune a new scorer.
- Fresh-process replay of the selected checkpoint and complete ViperCloud persistence.

## Reviewed attachment hashes

| Attachment | SHA256 |
|---|---|
| Graph encoder specification | `51a18fe7b5f5a3baa484b2fb1e8620acb2ce6ca3576bd3c3c352e012b7af2ec2` |
| TxPert(2).pdf | `b606eda1354239d8fcf5bed94a4af198d06d578c82525c1c587135dfee898bd1` |
| AdaPert(3).pdf | `a7b79ed73367493faa124ca967e1caced6a86ac3dce5036893043e74034198bd` |
| STRAND PDF | `fbb7a03eca745e7b4cf013c19e05a5a74b720c610da69f8253d68243dbdb4ce5` |
