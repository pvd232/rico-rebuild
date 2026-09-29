# External DepMap coessentiality relation — 2026-09-25

A genuine external gene-effect matrix was downloaded, verified and converted into the DepMap relation for the unified encoder experiment. This relation is our adaptation of the heterogeneous graph design; it is not a relation supplied by canonical TxPert. No benchmark treated-cell response, FIT response coefficient, TUNE/HOLD outcome or split membership was opened to build this graph.

## Source and recovery

The historical inventory recorded a resolved `depmap_public_gene_effect` source, but its actual bytes were absent from the inspected old checkout. A complete index of the Viper `machina/rico` workspace contained 2,467 objects with no DepMap, essentiality or gene-effect object paths. The legacy download script's file identifier was not used as proof of the release.

Instead, the official Figshare article API was queried at `https://api.figshare.com/v2/articles/27993248/versions/1`. Its metadata identifies **DepMap 24Q4 Public**, version 1, DOI `10.25452/figshare.plus.27993248.v1`, licensed CC BY 4.0. The primary release page is [DepMap 24Q4 Public](https://plus.figshare.com/articles/dataset/DepMap_24Q4_Public/27993248/1).

| File | File ID | Bytes | Verification |
|---|---:|---:|---|
| CRISPRGeneEffect.csv | 51064667 | 428,678,699 | Official MD5 and local SHA256 |
| Model.csv | 51065297 | 645,696 | Official MD5 and local SHA256 |
| README.txt | 51065795 | 43,103 | Official MD5 and local SHA256 |

Gene-effect MD5: `6edf7ade09b9b34199210b559d4745d3`.

Gene-effect SHA256: `3d8f3ec6dbf2db7ff834b79b508622ec0b226f3518003fe96ecf5a4fcf167e3b`.

The matrix contains **1,178 cell lines × 17,916 genes**. Column labels carry Entrez IDs; exact Entrez matching maps 2,001 of the fixed 2,057 catalog genes to source columns and emits canonical catalog HGNC IDs. There is no fuzzy symbol mapping.

## Fixed graph policy

The policy was fixed before model training or TUNE/HOLD evaluation. It was not selected by a threshold sweep.

1. Retain genes observed in at least 90% of the external cell lines. This retains **1,938 genes**; missing or insufficiently observed genes retain no DepMap edges.
2. Compute exact pairwise-complete Pearson correlation across observed external gene-effect values. There is no zero filling or other missing-value imputation. Actual included gene pairs share at least **1,161 cell lines**.
3. For each retained gene, choose its twenty largest strictly positive correlations, excluding itself. Use stable catalog order to break ties.
4. Symmetrize the union, deduplicate edges and retain binary relation membership for GAT attention.

The first build deliberately stopped when nonfinite source entries were detected. The final script handles them explicitly with pairwise-complete correlation and coverage filtering. Ten deterministic pairs were checked against direct `numpy.corrcoef` on their common observed rows; errors were below `1e-10`. The graph has **63,178 directed edges / 31,589 undirected edges**, **119 isolated catalog nodes**, and node degree min/median/max **0 / 25 / 225**. Assertions verified valid axes, symmetry, no duplicate edges and no self edges. The trainer adds its own self loops.

The source is an external Chronos viability screen across many cell lines. It provides a coessentiality prior, not a K562 expression-response graph. Its edge interpretation and coverage differ from PPI, directed GRN and GO.

## Reproducibility

| Artifact | Value |
|---|---|
| Output NPZ schema | `hgnc_ids[2057]`, `relation_depmap[2,63178]`, `observed_mask[2057]` |
| Output NPZ SHA256 | `233492bdb9ea5652456c46c442c6189946e726d590be9e3ef44c428e9a79f348` |
| Output NPZ bytes | 150,721 |
| Catalog SHA256 | `5b7aa2c922f5bb46eceb9dafc02621d0c4170b1f2dc16d0ad5c57a62dd4786c2` |
| Executed script SHA256 | `fd378dad60e8ab27060537e9b5a5def122f5739310f217511680502be320d766` |
| Derived Viper revision | `2915d95e38db8f8606f0349b3fe5378b51b0a319cca9ecaddba841202c03d727` |
| Source Viper revision | `26340653944c80d78c8066c4fc20c3b65c25aede2677293e9a69fcfaff25d13b` |

Both revisions are in `pvd232/rico_rebuild`, bucket `mantra-mlfg-prod-uscentral1-8e7a`, prefix `viper`; every published file was verified after publication. Derived paths start `experiments/depmap_24q4_external_relation/derived/`; source paths start `experiments/depmap_24q4_external_relation/source/`.

Repo-ready companion files are `prepare_depmap_relation.py`, `depmap_metadata.json`, `depmap_download_receipt.json`, `depmap_derived_cloud.ref.json`, and `depmap_source_cloud.ref.json`. The full official article API response is pinned with both cloud snapshots.

On `mantra-rico-l4-regular-2`, the raw source is under `/home/machina/rico-controlstate-stopping-experiment/depmap_asset_audit/`; the relation and metadata are under `/home/machina/rico-controlstate-stopping-experiment/unified_identity_extra_relations/`.
