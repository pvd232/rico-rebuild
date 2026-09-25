# Authoritative cloud priors and completed context-feature construction

## Correction to the earlier preparation report

The earlier `graph_context_universe_preparation_results.md` stopped at local-cache coverage and obsolete producer lineage. It was not an adequate inventory of Viper Cloud. The corrected producers are under `pvd232/rico_rebuild`, while some immutable upstream sources remain under `machina/rico`. Both namespaces are followed through their actual recorded references rather than substituted by assumption.

Run `36095850817` recovered 65 checksum-verified artifacts from 16 successful producer runs and 53 stages. Sixty-eight artifacts are referenced in the full manifest; three large source payloads were initially left as references and subsequently materialized for feature construction. The complete authoritative namespace inventory contained 7,889 objects. No K562 held-out treated-response arrays were read in recovery or feature construction.

## Corrected producers

All three corrected producer runs use source commit `8b9024ebaac9efd3ce51e19309477787c673e02c`.

| Prior group | Authoritative Viper producer run |
|---|---|
| PPI union, corrected APID ingestion, PPI spectral, CORUM | `01M38N4WY7C9VRB6AQ1A1TVB1J` |
| Gene family and source-derived Joung TF atlas | `01M38P15QSE4Z1TPWEG1KEGH1H` |
| Multiplex diffusion / PPR source | `01M38PBZAZKWN4AFJKSTCRA9BX` |

The recovered APID input is 308,514,025 bytes, SHA-256 `a9db754725ea3b9136f4bb5c8432634326b6874300721ec3bc99a50f43fedfba`. Its corrected original-catalog producer reports 1,136,836 source rows and **459,429 accepted interaction records**. Accepted records are not unique undirected graph edges. The dedicated corrected APID MITAB parser checks both taxon columns and resolves symbols plus UniProt accessions, rather than the obsolete parser used in the earlier context preparation.

The recovered PPR-source prior has SHA-256 `7f10b8ee8fe04e11044db332812dacf81f27789ad6bb1076aa3b97cac9ecb65c`. This is exactly the file identity already used by the accepted baseline's `correct_0580_shared/grn_ppr_src.npz`; its provenance is resolved, not missing.

## Completed expanded graph

Run `36096477065` built and independently checked the expanded source-backed feature bundle. The fixed-intrinsic continuation in run `36096982433` then completed, including exact target-row checks. That latter workflow failed only in the subsequent snapshot-publication code, before any model training; the completed feature artifacts were retained.

| Quantity | Verified value |
|---|---:|
| Original target genes | 2,057 |
| Additional one-hop context genes | 15,224 |
| Total context genes | 17,281 |
| Expanded unique undirected edges | 1,089,974 |
| Restricted induced target-to-target edges | 92,716 |
| Corrected cached target graph edges | 93,608 |
| Mapping-rebuild changed target edges | 892 |
| Targets gaining additional neighbors | 2,045 |
| Isolated restricted targets | 43 |
| Isolated expanded targets | 8 |

The expanded graph includes corrected APID source consumption. With the full approved-HGNC candidate lookup, APID contributes 1,136,729 accepted records, of which 1,117,976 have two resolved nonidentical endpoints. These provider record counts precede deduplication and restriction to the final one-hop context universe.

The canonical lookup gives approved gene symbols precedence, excludes ambiguous aliases and ambiguous accession-to-gene assignments, and retains named HGNC row axes. Sixty-four ambiguous accession assignments are excluded from graph parsing. This is a specified and validated mapping policy, not proof that every source identifier has a perfect biological mapping.

The model comparison uses the restricted graph as the exact induced target block of the expanded graph. Consequently, the separate mapping-rebuild change is not silently counted as the effect of adding context nodes. Both structural arms use the same graph source, mapping policy, and identical full-universe feature files.

## Completed fixed-intrinsic features

The final feature bundle is at `/home/machina/rico-controlstate-stopping-experiment/graph_context_cloud_features/fixed_intrinsics_v1`. Its `feature_receipt.json` SHA-256 is `f1b1d8332dd5e398c6cb635fe92768457bd5beae36d76fc12bcd51d5cb36c20e`.

| Prior | Shape | Covered rows | Covered additional rows |
|---|---|---:|---:|
| gene_family | 17,281 x 8,810 | 17,281 | 15,224 |
| ppi_spectral | 17,281 x 128 | 17,274 | 15,224 |
| grn_ppr_src | 17,281 x 256 | 17,281 | 15,224 |
| corum | 17,281 x 128 | 430 | 216 |

Every context gene has a constructed, named row in each artifact. A false coverage mask is an explicitly constructed source-missing or nonmember row, not an unbuilt row silently padded as observed data. In particular, most genes are not members of the retained CORUM complexes.

For gene family, the original 8,810 feature columns, original annotation responses for previously covered accessions, original feature frequencies, and original maximum-active-feature rule are preserved. For CORUM, the exact original 128 complex IDs are reconstructed, named, and preserved. **All 2,057 original gene-family and CORUM rows reproduce the original corrected artifacts exactly.** Additional source-backed memberships are added only in those same columns.

PPI spectral and PPR coordinates are explicitly rebuilt on the full context universe. Both structural arms consume these same rebuilt representations. A separate rebuilt-features/context-off arm is included so the representation change can be distinguished from graph-node expansion. This is not falsely characterized as an exact out-of-sample extension of the old spectral coordinates.

## Expanded UniProt snapshot

The original cloud provenance includes the exact seven-field UniProt query recipe. Replaying that recipe for the expanded HGNC accession universe requested 16,410 accessions; all 16,410 were returned. The returned accessions cover 16,436 gene rows because accession-to-gene relations are not strictly one-to-one. The observed release is `2026_03`.

These expanded response bodies are a **new, separately pinned external-annotation snapshot**, not historical cloud response bytes. Each request URL, requested and returned accession list, response SHA-256, byte count, release headers, and missingness receipt is retained. Historical response bodies take precedence for accessions already used by the original intrinsic features. Existing APID, HGNC, CORUM, PPI, and Joung source versions were not silently replaced by current database releases.

## Preserved diffusion limitation

The inherited PPR construction uses signed PPI spectral similarities, the absolute Joung matrix, and row-sum gates/clamps. In this expanded reconstruction its transition matrix has only **one positive-outdegree row and 498 nonzero entries**, with 169,552 nonzero restart entries. The construction is finite, and implicit forward and transpose operations were checked against the dense implementation on a toy fixture.

This is a limitation of the inherited operator: the resulting representation should not be described as broad PPI diffusion merely because it is named PPR. Its formula was preserved instead of changing the model during the node-universe test. Evaluating a corrected transition operator is a separate experiment.

## Saved evidence and continuation

Cloud recovery: Actions run `36095850817`, artifact `10847771451`, archive SHA-256 `3d27e3364c42a6fefc6afb142f0d6d54d0cc8c296dcddc03abea049269624a49`.

Full feature build: run `36096477065`, artifact `10847577987`, archive SHA-256 `1e6ad9554d341d79c38d27b96ead49fdf7cf0b8971f9c96fa4183d142d2b2c86`.

Fixed-intrinsic receipts: run `36096982433`, artifact `10847748505`, archive SHA-256 `3f892d936dc98dd5792df1519c37a54dae65ce4e77eba77a0379ecdce4828e5c`.

The initial publication attempted to use an arbitrary JSON digest as a Viper revision ID. Viper correctly rejected the seal. Publication was corrected to use the SDK's `manifest_revision` over sorted path, byte-count and content-digest tuples. The continuation workflow is run `36097502308`, preserving all completed scientific work. Its execution status and predictive results must be read from the completed workflow and comparison report; this file does not claim the model comparison has finished.

No accepted source artifact, checkpoint, production default, or existing experiment was overwritten or deleted. Standalone experiment bundles published through the Viper SDK are explicitly identified as immutable snapshots, not misrepresented as native Viper stage executions.
