# Cloud-backed node-universe comparison: completed with HOLD reporting

## Execution and decision

GitHub Actions run **36101362962**, job **107964333212**, completed successfully on the self-hosted L4 at commit **6734d9da8a256790f99773c841b31cdd3550f470**. All 39 prespecified models (13 identity configurations x 3 paired seeds) completed training, frozen TUNE selection, HOLD prediction, HOLD scoring, independent replay, and immutable Viper Cloud publication. No model was promoted and no accepted input, model, or default was overwritten.

The TUNE-selected expanded configuration scored **0.566123068 canonical HOLD Pearson-delta**, with three-seed mean **0.564594030**. The original asymmetric model reproduced **0.570738316 canonical**, mean **0.570699275**. The selected expanded recipe therefore did not improve the working model.

The primary matched structural comparison was fixed before this experiment at context-penalty multiplier 16. At that multiplier, expanded context minus restricted context was **-0.000183155 mean HOLD**, with a conditional paired-perturbation bootstrap interval **[-0.002081541, +0.002080778]**. There is no established improvement from expansion in that comparison.

## Cloud provenance recovery

The corrected artifacts were in the authoritative **viper/pvd232/rico_rebuild/** workspace. The preceding incomplete preparation followed older **viper/machina/rico/** snapshots and local materializations. Missing rows in those local matrices were not evidence that the source provenance or corrected interaction artifacts were unavailable.

Recovery run **36095850817**, artifact **10847771451**, inventoried 7,889 objects in the authoritative workspace, followed 16 resolved runs and 53 resolved stages, and materialized 65 of 68 referenced scientific artifacts with matching byte identities. Large sources could be streamed rather than duplicated on disk. The pinned source implementation commit was **8b9024ebaac9efd3ce51e19309477787c673e02c**.

Relevant corrected producer runs:

| Prior or artifact | Viper producer run | Artifact SHA-256 |
|---|---|---|
| Gene-family prior | 01M38P15QSE4Z1TPWEG1KEGH1H | f90ef187ef55b69e7ce08e9359e5c2c3d397401f0f25680fc304d62623d4bbc6 |
| Corrected PPI edge archive | 01M38N4WY7C9VRB6AQ1A1TVB1J | c5d280dcdafed133e5438bd20599b3a9eef64fad28a2085148fa4884c5e591f2 |
| Corrected PPI spectral prior | 01M38N4WY7C9VRB6AQ1A1TVB1J | abc154a3df4e9b66d7a97f4b8ad3504f35563f4e7b0914ed33dca216418c5c6f |
| CORUM prior | 01M38N4WY7C9VRB6AQ1A1TVB1J | 498963bc8d35464bd2826996cc2cc45c3b85839d1adb6a37198fe9df422a17ab |
| GRN-PPR source prior | 01M38PBZAZKWN4AFJKSTCRA9BX | 7f10b8ee8fe04e11044db332812dacf81f27789ad6bb1076aa3b97cac9ecb65c |

The corrected target-catalog PPI producer reports **459,429 accepted APID records**, rather than zero. These are accepted source records, not 459,429 unique target-target graph edges. The APID raw source checksum remains **a9db754725ea3b9136f4bb5c8432634326b6874300721ec3bc99a50f43fedfba**; the correction includes its ingestion rather than silently switching database releases.

## Feature extension and controlled comparison

The rebuilt context universe contains **17,281 genes**, comprising the original 2,057 perturbation genes and **15,224 additional genes**. Its binary undirected graph has **1,089,974 unique edges**. The restricted graph is the exact 2,057-node induced block of that same rebuilt graph, with **92,716 unique edges**. Of the perturbation genes, 2,045 have additional neighbors; isolated targets decrease from 43 to 8.

The corrected cached target graph had 93,608 edges. Broader identifier reconstruction changes 892 target-block edges relative to that cache. This change is not silently attributed to node expansion: corrected-cache and feature-rebuild controls precede the two matched structural arms. The restricted and expanded structural arms use exactly the same rebuilt source collection, target block, feature files, target self rows, and supervision.

Gene-family extension keeps the original feature vocabulary, feature frequencies, original annotation bytes for already-covered accessions, and activation rule. CORUM extension keeps the named historical complex columns. Original target rows replay exactly for both blocks. The PPI spectral and GRN-PPR coordinates are explicitly rebuilt over the expanded universe and shared by both structural arms; the rebuilt context-off control measures the effect of that representation change.

| Feature block | Assembled shape | Nonzero/coverage-mask rows | Additional covered rows |
|---|---:|---:|---:|
| gene_family | 17,281 x 8,810 | 17,281 | 15,224 |
| ppi_spectral | 17,281 x 128 | 17,274 | 15,224 |
| grn_ppr_src | 17,281 x 256 | 17,281 | 15,224 |
| corum | 17,281 x 128 | 430 | 216 |

Coverage masks do not imply that every gene has every biological annotation. In particular, zero membership in the fixed CORUM columns is allowed and explicitly masked; it is not fabricated node content.

For additional protein accessions, the recorded seven-field UniProt request recipe was replayed and the new response bytes were independently pinned. The snapshot reports release 2026_03, 16,410 requested accessions, and all 16,410 returned. These are newly collected and recorded responses, not falsely described as historical cloud response bytes. Previously covered accession responses retain precedence for exact historical gene-family rows.

The downstream contract remains the original asymmetric model: Q=[0,0,Family64], K=[0,observed Response64,Family64], one shared Hopfield encoder, full 1,427-FIT donor bank, original donor-KL target, 90 optimizer updates, fixed response coordinates, and deployment-routed predicted-control gene shift. Neither observed HOLD responses nor observed HOLD control states enter descriptor construction or prediction.

## All prespecified HOLD results

Canonical means seed 123457. Means average the independently scored models for seeds 123457, 123458, and 123459; these are not ensembles. Every model's checkpoint and inference policy were selected on TUNE. Larger rho means stronger shrinkage of neighbor-feature blocks, not stronger biological influence.

| Configuration | Context penalty rho | Mean TUNE PD | Canonical HOLD PD | Three-seed mean HOLD PD |
|---|---:|---:|---:|---:|
| Original asymmetric cached identity | off | 0.333681464 | 0.570738316 | 0.570699275 |
| Corrected cloud priors, context off | off | 0.335160563 | 0.568325222 | 0.568953892 |
| Rebuilt shared features, context off | off | 0.334575723 | 0.566849053 | 0.566237569 |
| Restricted context | 0.25 | 0.318816453 | 0.546208620 | 0.546893080 |
| Restricted context | 1 | 0.327812483 | 0.557524502 | 0.556862891 |
| Restricted context | 4 | 0.334533314 | 0.564185143 | 0.562169055 |
| Restricted context, TUNE-selected | 16 | 0.336272240 | 0.566232562 | 0.565338234 |
| Restricted context | 64 | 0.335291743 | 0.567068934 | 0.566505551 |
| Expanded context | 0.25 | 0.326428076 | 0.555628300 | 0.556777497 |
| Expanded context | 1 | 0.332129627 | 0.565416753 | 0.563351989 |
| Expanded context, TUNE-selected | 4 | 0.335635245 | 0.566123068 | 0.564594030 |
| Expanded context, primary fixed contrast | 16 | 0.335536629 | 0.566563606 | 0.565155049 |
| Expanded context | 64 | 0.335113615 | 0.567184150 | 0.566433430 |

The TUNE-selected restricted arm is rho=16 and the TUNE-selected expanded arm is rho=4, with rebuilt context-off eligible in both selections. Separately selected expanded minus restricted mean HOLD is **-0.000744158**, conditional interval **[-0.006290314, +0.005329482]**. The selected expanded recipe is worse than the original asymmetric model in all three seeds, with mean difference **-0.006105274** and conditional interval approximately **[-0.01342294, +0.00123924]**.

At equal rho=4, expansion improves mean HOLD by **+0.002425005** over restricted context, interval **[-0.001641754, +0.007442623]**; that is a partial rescue relative to a weakened comparator, not a gain over context off. At rho=16 the structural difference is essentially zero. Rho=64 has the best observed expanded HOLD, mean **0.566433430**, but it was not selected by TUNE and has not been substituted for the selected result.

The changes preceding explicit neighbor aggregation are important: corrected cloud priors change mean HOLD by **-0.001745388** relative to the original; rebuilding the graph-derived features changes it by a further **-0.002716339**. Thus **-0.004461727** of the selected recipe's loss relative to the original appears before the added mean-neighbor blocks. This experiment does not justify attributing the full loss to the extra nodes.

All bootstrap intervals use paired perturbation resampling conditional on these three fixed models. This HOLD split has been used repeatedly during development; these are developmental benchmark results, not selection-adjusted estimates or an untouched final test.

## Feature-operator limitation

The recorded rebuilt `grn_ppr_src.json` diagnostic reports only **one positive-outdegree transition row** and **498 transition nonzeros**, while the restart operator has 169,552 nonzeros. Its formula preserves the inherited signed PPI-spectral similarities and row-sum gates/clamps. Small-operator tests matched dense forward/transpose and projection-Gram calculations, but that arithmetic check does not establish useful regulatory semantics. The primary structural comparison is matched on this same feature artifact, yet the result is not a blanket test of well-conditioned GRN diffusion or every wider-context encoder. This diagnostic was not silently repaired during the comparison.

## Failure recovery and verification

Run 36097502308 completed feature construction/publication and identity preparation, but failed the strict historical baseline assertion before any HOLD scoring. Its workflow omitted the original **CUBLAS_WORKSPACE_CONFIG=:4096:8** setting. The completed run restores the original CUDA workspace and allocator settings before GPU initialization, reuses all completed feature bundles, and prepares a separate comparison output directory rather than modifying the failed run's outputs.

The original model's selected encoder tensors match the historical checkpoints exactly in all three seeds (maximum absolute tensor difference 0). Its canonical HOLD also reproduces exactly: **0.5707383155822754**. Verification reconstructed all 13 identity packs exactly and replayed all 39 HOLD prediction matrices exactly, with independent NumPy float64 correlation checks. All predictions were frozen before observed HOLD responses were opened for scoring. The verified summary SHA-256 is **63103a419ca0c90d41da805ead698694d156870c24f7bf380841d8f1d08fd49e**.

## Saved outputs and provenance

Branch: **paper/graph-context-universe**.

Actions artifact: **10849228476**, `graph-context-cloud-comparison-36101362962`, 265,228,763 bytes. Downloaded archive SHA-256 independently checked as **470975b4ea03398e632fc940d7e8e722390748cc21230c188763f3abcff27ebb**.

Runner comparison directory: `/home/machina/rico-controlstate-stopping-experiment/graph_context_cloud_comparison/cublas_parity_v2`.

Viper Cloud workspace: owner **pvd232**, workspace **rico_rebuild**, bucket **mantra-mlfg-prod-uscentral1-8e7a**, prefix **viper**.

Feature snapshot revision: **e4b07ba4132bb7814f74832cb7fb6596733ae6e598e54746476297b269ca72f4**.

Completed comparison snapshot revision: **a9c9f442b2dc96bdb16a1388cf582c34593dc6c773244e342599a1bc5ac217b9**.

Comparison publication manifest: `experiments/graph_context_universe_cloud/comparison/publication_manifest.json`, SHA-256 **9aa63719d21063f4392af4811b579663eb37d96d96ae9d8e38aef46e6db3613e**, 40,619 bytes. The cloud snapshot contains 221 files, each checked through Viper's immutable file-reference API.

These experiments ran as standalone GitHub Actions computations, with original native Viper producer references and new artifacts published as immutable Viper snapshots. They are not mislabeled as native Viper stage executions. The cloud receipts explicitly record `native_viper_stage_execution=false`.
