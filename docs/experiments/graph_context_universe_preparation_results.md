# Expanded graph context: verified preparation, prediction ablation not yet completed

## Status

The requested node-universe prediction comparison is **not complete**. No expanded-universe model has been trained, no new checkpoint has been selected, and no new HOLD Pearson-delta has been computed. This is an input-construction result, not evidence for or against prediction gains from a larger graph. The remaining dependency is genuine, compatible four-prior feature construction for additional nodes.

GitHub Actions executed on the self-hosted L4. The main completed graph construction is run `36093889819`, job `107941900058`, at commit `d5ffa404bafe991f6b5192b7e347cfea62d5df40`. The matched topology boundary and cache reclamation completed in run `36094719800`, job `107944439038`, at commit `55c36aa3e53b72ebf6c07df69727cbcd6199199c`. All numerical values below come from those runs' saved JSON and execution logs. No accepted prior, checkpoint, or production default was overwritten.

## Measured universe

The construction preserves all original 2,057 perturbation genes and adds resolvable one-hop neighbors from the same pinned source collection. The resulting node universe has **17,088 genes**, including **15,031 additional genes**. This is a measured count under the specified identifier policy, not the approximately 11,000-node estimate in the design specification.

| Quantity | Measured value |
|---|---:|
| Original perturbation nodes | 2,057 |
| Additional one-hop context nodes | 15,031 |
| Total context nodes | 17,088 |
| Original binary undirected edges | 92,984 |
| Edges in re-parsed induced context graph | 1,051,218 |
| Edges in matched expansion preserving original target block | 1,052,169 |
| Target-to-additional-node edges | 358,611 |
| Targets receiving at least one additional neighbor | 2,045 |
| Mean additional neighbors per target | 174.336899 |
| Isolated original targets before expansion | 44 |
| Isolated targets in matched expanded graph | 8 |
| Additional nodes with rows in all four frozen prior artifacts | 0 |
| Expanded-universe prediction models trained | 0 |
| New HOLD PD | Not evaluated |

The graph is sparse CSR. No dense 17,088-by-17,088 matrix was materialized. The full approved-HGNC identity candidate table had 45,054 entries; those are not all claimed to be interacting or feature-covered nodes. The one-hop universe was extracted after parsing.

## Source and identifier handling

The actual retained union sources are BioGRID, IntAct, HuRI, APID, Complex Portal, and ComPPI interactions. ComPPI localizations are also restored because they belong to the original spectral-prior source collection. These are not STRING edges. Raw bytes were recovered from their original immutable Viper scientific-source references, including checksum-verified pointer, run, attempt, and stage metadata. No current database release was silently substituted.

Original catalog rows occupy the first 2,057 indices. Added nodes use approved HGNC identifiers from the pinned HGNC snapshot. Original symbol, alias, and Ensembl lookup priorities are preserved. New aliases are admitted only when unambiguous and not already owned by the original lookup. The preparation excludes 1,829 ambiguous extra alias keys and 48 extra keys colliding with original lookup keys. These counts describe the implemented lookup rule, not proof of perfect biological identifier resolution.

Re-parsing with the broader lookup removed 951 edges from the original target-to-target block and added zero. The re-parsed original induced graph had 92,033 edges, all present in the original 92,984-edge graph. That change must not be attributed to additional context. Therefore, a second explicit comparison graph retains the original target-to-target block byte-for-byte at the matrix level and takes only new-node-incident edges from the expanded graph. Its total is 1,052,169 edges. Both graph versions and the removed-edge matrix are saved, rather than silently replacing the historical graph.

The original provider parsers were retained. Under those parsers, APID contributed zero resolved edges even with the expanded lookups. This is a source-consumption limitation, not a claim that APID has no relevant interactions. The graph preparation does not repair all inherited mapping or provider parsing issues, and its edge counts must not be described as a complete, independently curated human PPI network.

## Feature coverage: the actual unfinished dependency

All four current descriptors have precisely the original perturbation-row universe:

| Prior | Cached shape | Nonzero coverage-mask rows | Rows for additional context genes |
|---|---:|---:|---:|
| gene_family | 2,057 x 8,810 | 2,057 | 0 |
| ppi_spectral | 2,057 x 128 | 2,050 | 0 |
| grn_ppr_src | 2,057 x 256 | 2,057 | 0 |
| corum | 2,057 x 128 | 214 | 0 |

A missing row is different from an existing row with a legitimate zero feature or false coverage mask. No additional row has been silently padded with zeros, inferred from neighbor features, or treated as an observed intrinsic descriptor. The graph expansion has therefore not supplied a usable four-prior node matrix to the prediction model.

The original UniProt response collection was queried for the original catalog. Among the 15,031 additional genes, only 13 have any overlap between their pinned HGNC-listed UniProt accessions and accessions present in that response collection. The other 15,018 have no such overlap. Even the 13 overlapping genes are not asserted to have complete feature rows. This measures local source-cache coverage, not worldwide availability of biological annotations.

Code inspection also establishes that ppi_spectral and grn_ppr_src are graph-derived compressed representations, rather than gene-independent database tables that can simply be indexed for new genes. The inspected PPI spectral builder centers a source-specific interaction feature matrix and applies randomized SVD; its published cache contains E, mask and the original HGNC axis. The inspected multiplex GRN stage uses PPI spectral similarities, the Joung TF-atlas, gene-family-based restart for orphans, PPR and a 256-dimensional projection. Exact provenance and coordinate compatibility of the currently accepted GRN cache still need to be resolved before claiming an exact extension. CORUM's current 128 coordinates are selected complex memberships, not a CORUM SVD.

## Work required before a valid prediction comparison

The specification's node-universe comparison requires identical features and graph source. To preserve that interpretation, additional genes need annotation-backed rows in fixed gene-family feature columns, fixed CORUM complex columns, and explicitly compatible spectral/PPR coordinates. No such extension was completed in these runs.

Where a frozen projection can be reconstructed and extended, its original target rows must replay before the larger graph is used. Where feature construction necessarily changes the representation of original genes, the experiment needs a separate feature-rebuild control: original cached baseline, rebuilt shared features with the restricted graph, and those identical rebuilt features with the expanded graph. Otherwise the reported difference would conflate new nodes with a new representation. This is the remaining implementation plan, not an executed experiment.

Once those inputs are ready, the original asymmetric Hopfield contract, full FIT donor bank, frozen response targets, donor-KL objective, corrected predicted-control gene-shift path, paired seeds, and existing context-penalty grid can be reused. Every trained arm must include HOLD PD in its completed report; no extra approval is needed for scoring. The current absence of a HOLD result is because this prediction stage has not been reached, not because HOLD reporting was deferred after training.

## Disk failure and bounded-disk recovery

The initial source-materialization run `36093776610` failed while restoring IntAct with `OSError: [Errno 28] No space left on device`. The runner reported zero free disk space. The failed operation was a local source restore, not model training.

The successful recovery streamed the entire **6,486,607,942-byte** IntAct source through the existing TSV parser while computing its raw-byte SHA-256. It parsed **1,173,271 rows** and matched SHA-256 `68b68cec80f41f48e792d255fdf3065bd722edd104d99dab800e3472e6b59a29`. No on-disk IntAct copy was needed. The streaming run finished with 190,439,424 free disk bytes.

The boundary run then reclaimed only verified, reproducible raw download copies created in this new experiment's dedicated cache. Each deleted copy's exact byte count, SHA-256, and immutable cloud location were recorded first. It reclaimed 563,577,823 source bytes; free space rose from 186,212,352 to **749,879,296 bytes**, approximately 0.75 GB decimal. Existing experiment runs, accepted inputs, checkpoints, and cloud sources were not deleted or modified. Disk remains tight for a larger feature build and will need bounded-memory/disk execution or additional storage; broad deletion is not authorized by this preparation.

## Verification scope

Checks verified saved-file hashes, full source-stream checksum, unique context HGNC IDs, graph symmetry and absence of self-loops, original target-block equality in the matched graph, the explicit changed-edge counts, and cached feature coverage. A fresh workflow step reloaded the saved matched graph and verified the exact original induced block and artifact hashes. These are graph/input checks, not model checkpoint replay, predictive validation, or proof of all biological mappings.

Observed TUNE/HOLD treated-response arrays were not loaded in these graph-preparation jobs. No model was trained or promoted. The earlier asymmetric baseline's canonical HOLD 0.5707383155822754 and the previous graph-augmented ridge result are historical references only; neither was rescored here.

## Saved artifacts

Branch: `paper/graph-context-universe`.

Source pointer resolution: run `36093557632`, artifact `10845609641`.

Expanded graph preparation: run `36093889819`, artifact **`10847545213`**, ZIP size 14,074,243 bytes, SHA-256 `4fe1bf3c4387fa93e138a03dd709e3da36ea327d0095c3d03d1872a5512d62f0`.

Matched graph boundary: run `36094719800`, artifact **`10846911052`**, ZIP size 4,073,656 bytes, SHA-256 `6c20469fd0fee02cbe03bb92c1cdde321787213544850040d0fc3e0a30db8aa9`.

Runner outputs:

- `/home/machina/rico-controlstate-stopping-experiment/graph_context_universe_stream/36093889819`
- `/home/machina/rico-controlstate-stopping-experiment/graph_context_universe_boundary/36094719800`

The first contains raw-resolution receipts, sparse graphs, source-attributed resolved endpoint records, named node axes, source/feature coverage, and streaming receipts. The second contains the graph preserving the original target block, changed-edge matrices, the four-prior readiness report, cache reclamation receipt, and verification hashes. The feature-extension and prediction stages remain unfinished.
