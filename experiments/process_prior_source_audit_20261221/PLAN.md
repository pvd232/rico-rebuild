# Process prior source recovery and coverage audit

Proposed VIPER experiment: `process_prior_source_audit_20261221`  
Variant: `canonical`; deterministic replicate: `seed_0`.  
Baseline source revision: `f7255ae9177f907405bf9327dd3a97769441ec07` (paper/rico-replay).  
Status: discovery and historical evidence review started; the native execution plan and full source restoration have not yet been run.

## Question

Which of the biological source assertions lost or flattened during the earlier RICO architecture simplification are still recoverable, valid, and incrementally informative relative to the pinned gene catalog and process-exposure baseline?

This experiment is a CPU-only source and coverage audit. It does not change the active MIL architecture, process-exposure compiler, training objective, partition, response arrays, or baseline artifacts. DepMap fitness/coessentiality is an expressly permitted external prior, distinguished from external expression-response experiments. Do not import external perturbation response profiles or outcome-derived features other than this declared DepMap exception. Record provenance and ambiguous lineage rather than silently treating unknown evidence as eligible.

## Historical decision record

The September 30 mechanism experiment tested one activity-to-expression implementation, not independently matched source additions. The continued AG control, real mechanism and shuffled mechanism scored 0.615846, 0.615511 and 0.615561 HOLD Pearson delta, respectively; real minus shuffle was -0.000050 (paired identity-bootstrap interval [-0.000160, +0.000051]). Removing GO-CAM at the saved checkpoint changed HOLD prediction RMS by 1.32e-7. The readout itself could warp the backbone's predictions far more substantially than the mechanism input: the ratio of RMS changes was 43.5. See [original report](../../docs/results/direct_mil_gap/regulatory_priors/MECHANISTIC_HETEROGRAPH.md).

The fresh 224-update comparison scored 0.619210641 (baseline), 0.619135903 (real) and 0.619127199 (shuffled) on HOLD; real-minus-shuffled interval included zero. Eighty of 272 HOLD identities had no candidate terminal route and 25 more had very weak activity. These are development comparisons conditional on the historical model/split. [Fresh comparison](../../docs/results/direct_mil_gap/regulatory_priors/fresh_unified_v1/RESULTS.md).

The [saved checkpoint channel audit](../../docs/results/direct_mil_gap/regulatory_priors/channel_audit_v1/RESULTS.md) specifically found that removing direct eCLIP terminal activity raised HOLD by 0.000132 and removing RNA-process terminal targets raised it by 0.000163. Both channels also performed worse than their shuffled controls in isolation. These are numerical diagnostics of that particular terminal mapping after 28 updates, not independently retrained source-level ablations, and the report expressly does not reject the binding evidence itself.

The [cleanup decision](../../docs/results/direct_mil_gap/regulatory_priors/process_cleanup_v1/RESULTS.md) removed the old 13-channel terminal route: disabling it changed HOLD from 0.620002092 to 0.620004282 in a saved-checkpoint intervention; direct memberships retained about 98% of the observed learned program gain; the six-update matched continuation was 16.6% faster. The report explicitly retained the compiled TF, AG and RNA material as source assets. The source inputs were not independently rejected. The simpler direct process-exposure builder was reconstructed from original inputs on October 5 (commit 3bb0205b), and superseded configurations were archived October 6 (43c700f1).

Other historical sources:

| Source | Evidence and interpretation |
|---|---|
| GOA / UniProt | [Current annotation compiler](../../src/rico/priors/gene_annotations.py) retains GO MF/BP/CC, HGNC groups, UniProt keywords. [October direct GO removal](../../docs/results/direct_mil_gap/regulatory_priors/architecture_cleanup/SOURCE_ABLATION_SUMMARY_20261004.md) had +0.001054 TUNE and -0.000511 HOLD in one seed, both conditional intervals spanning zero; baseline retained. [Historical GO operator study](https://github.com/pvd232/MANTRA/blob/fc483d93321de19d94029dbd3ac6cde9b5d13769/experiments/v360_hail_go_operator_prior_v343/diagnostics/RESULTS_REPORT.md) used a different architecture and estimand, so cannot establish a source-wide rejection. |
| Complex Portal | [MANTRA v1604 import](https://github.com/pvd232/MANTRA/blob/a4932998b9f9004382f73410b28dfe7850835201/experiments/v1604_explicit_interaction_gpu_build/diagnostics/V1604_EXPLICIT_INTERACTION_GPU_BUILD_REPORT.md) reported 174 covered perturbation rows and 59 within-2,057 pairs. Later [PPI112 deduplication](../../docs/results/direct_mil_gap/PPI_DEDUPLICATION.md) explicitly retained it among six providers; the [parser](../../src/rico/priors/interactions.py) converts each complex to member presence and undirected pair edges. This is a representational change, not a source rejection. |
| EpiFactors | [MANTRA v870 journal](https://github.com/pvd232/MANTRA/blob/afe96d6c23bbe35054813419728e93208e4b1dbb/experiments/v870_multiresource_regulator_prior_bundle/JOURNAL.md) and [bundle report](https://github.com/pvd232/MANTRA/blob/afe96d6c23bbe35054813419728e93208e4b1dbb/experiments/v870_multiresource_regulator_prior_bundle/diagnostics/raw_resource_bundle_v1/RESOURCE_REPORT.md) record acquisition of v2.1 on 2026-03-30 (796 unique symbols), for an intended next conditioned Hopfield consumer. No independently matched EpiFactors rejection found. |
| DepMap | The [raw](../../archive/reports/depmap_source_cloud.ref.json) and [derived](../../archive/reports/depmap_derived_cloud.ref.json) 24Q4 receipts remain available; keep the declared fitness prior distinct from mechanism/membership descriptions. |

## Source recovery inventory (initial observed status)

Use the exact historical versions if recoverable; a later publisher release would be a separately labeled source artifact, never an implicit replacement.

| Source | Source locator | Verification status |
|---|---|---|
| GO-CAM | [Git archive](../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_v1/pathway_like_go_cams.ttl.tar.gz); [source receipt](../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_v1/source_receipt.json) | Actual SHA-256 `5675e36ddee332d5e8b6d22fdd826427741eb570cddc0d3f32f8d64d036df661` matches receipt; 1,531 archive files. |
| eCLIP | [Git archive](../../archive/reports/direct_mil_gap/regulatory_priors/mechanism_v1/eclip_sources.tar.gz), same source receipt | 147 archived file members (145 BED files + two metadata files), all size and SHA-256 verified; archive SHA-256 `2dd1259e1f4075f51f1797ca8223108712eb9a7ef44b8b03f679e0713e2c16e0`. Historical GENCODE v29 annotation is a separate required source, not in this tar. |
| Complex Portal | [VIPER run](../../experiments/prior_source_complex_portal/runs/canonical/01M2QJDR31A03W6867RZQ51H6C/attempts/1/resolved.yaml), cloud manifest in `gs://mantra-mlfg-prod-uscentral1-8e7a/viper/machina/rico/a65527a74d6c910d20f0047b20d9ff08d246c3faaa21e4402a61fc5ab304145d.manifest.json`; HF MANTRA v1604 source-cache archive | Live GCS manifest inspected: 5,292,514-byte `complex_portal_9606.tsv`, SHA-256 `29d3aeec7ede35e8686de3cf73620b5871c3e68d7ca069385153a9b28e80012a`. HF manifest agrees. Payload restoration pending. |
| GOA | HF dataset `pvd232/k562-gwps-raw`, commit `63d56222da2868c32a393a0cac813df6d44b116e`, `mantra_archives/experiments_v000_v700_c31bbb38e56a_20260419T201957Z/FILE_MANIFEST.tsv`; v360 `diagnostics/cache/goa_human.gaf.gz` | Manifest: 15,307,627 bytes, SHA-256 `938917f502ae4448babbcaf85019e4def54aaf6aa823b0a7ea894f4ad3da6ccb`; payload restoration pending. Record matching ontology version separately. |
| EpiFactors | Same HF dataset/commit, `mantra_archives/experiments_v000_v999_56a7cb90c_20260429T205847Z/FILE_MANIFEST.tsv`; `experiments/v870_multiresource_regulator_prior_bundle/assets/epifactors/` | Eight CSV/XLSX entries covering main, complexes, histones, lncRNAs; manifest presence established; raw bytes and original hashes pending. |
| DepMap | Pinned cloud source and derived snapshots above | GCS manifests read; raw gene-effect CSV 428,678,699 bytes SHA-256 `3d8f3ec6dbf2db7ff834b79b508622ec0b226f3518003fe96ecf5a4fcf167e3b`; derived NPZ 150,721 bytes SHA-256 `233492bdb9ea5652456c46c442c6189946e726d590be9e3ef44c428e9a79f348`. Payload restoration pending. |

Recover additional source assets only insofar as required for this audit. Search connected HF repos and GCS manifests, record negative searches, retrieve exact files or bounded archive portions instead of downloading entire historical repositories. Keep cloud objects unchanged. Verify historical archive/source manifests separately from each raw member. A manifest entry establishes historical registration, not current payload availability.

## VIPER execution plan (proposed)

Reuse the native pinned acquisition and restoration helpers in [plans/priors/sources.py](../../src/rico/plans/priors/sources.py), and the existing [prior inventory experiment spec](../k562_prior_inventory/spec.yaml) as the layout template. Declare the following distinct stages with named artifact outputs, input references, source digests, execution receipts and deterministic seed 0. This document is a design, not an executable declaration or completed run.

| Stage | Inputs | Outputs / acceptance evidence |
|---|---|---|
| `recover_prior_sources` | Original source receipts and archive members; catalog input provenance | `source_inventory.json`: source identity, release, size, digest, origin, archive member, retrieval status, licensing and known evidence lineage. Verified bytes or explicit unavailable status for each record. |
| `audit_source_identifiers` | Pinned gene catalog, current partition identities, source bytes | `mapping_audit.json` and source-local mapping ledgers: original IDs, uniquely resolved/ambiguous/unmapped counts, reasoned rejection categories; deterministic results and identical catalog identity/order. |
| `audit_assertion_semantics` | Recovered biological assertions and baseline source receipts | Typed assertion inventory with original source-record witnesses, source family, evidence category, duplicated/overlapping records and contradictory or unknown assertions; distinguish exact duplicate from shared biological pair. No imputed causal sign. |
| `audit_process_coverage` | Source audit outputs and existing process exposure artifact | `coverage.json`, `coverage.tsv`, source-to-source overlap and provenance summaries; counts by frozen split, incremental coverage and missingness with baseline parity. |
| `review_and_publish_audit` | All prior outputs | `AUDIT.md`, complete source and decision ledger, verified metric/result pointers and immutable manifest. No predictive model result or performance claim. |

The audit must not silently mutate the production baseline. Its [process exposure compiler](../../src/rico/priors/process_exposures.py) consumes Reactome v97, CORUM, MitoCarta, HGNC, transcript mapping and catalog inputs, with FIT-supported grouping. The [December process probe](../mil_residual_20261221/PROCESS_PROBE.md) records 1,404/1,703 FIT, 77/82 TUNE and 243/272 HOLD nonzero direct activities (333 uncovered in aggregate); this is the current documented baseline and must be independently reproduced before reporting increments. Separate structural annotation coverage from supported process coverage and distinguish overlapping sources from unique additions. Self-exclude FIT queries when reporting peer support. The audit consumes partition identities, never TUNE/HOLD expression outcomes.

## Review/acceptance

1. Verify every retrieved source size and SHA-256 where a receipt exists; explicitly report missing or changed copies, source licenses and evidence-lineage uncertainties.
2. Preserve original source IDs and all witnesses. Unmatched/ambiguous identifiers remain unresolved; no silent alias fallback.
3. Keep complex membership, molecular activity, binding/contact, functional association, and context distinct. The same gene pair across relation types is not automatically a duplicate claim.
4. Report deterministic counts and denominator definitions, baseline parity, unique source increments, pairwise source overlap and known gaps. Do not treat nonzero features as proof of causal activity or performance.
5. Preserve current experiment code and artifacts; no production graph modification or GPU work within this audit.
6. Test native restoration and identity semantics using relevant cases in [test_prior_sources.py](../../tests/test_prior_sources.py), [test_gene_annotation_sources.py](../../tests/test_gene_annotation_sources.py), [test_mil_process_exposures.py](../../tests/test_mil_process_exposures.py), and [test_prior_graph_compilation.py](../../tests/test_prior_graph_compilation.py). Follow repository-wide static validation requirements if Python changes are made.
7. Persist stage provenance and metrics via the active VIPER metric/verification contract; do not publish a metric until its evidence is verified. A source-by-source decision report records keep, revisit, or source not recovered, together with the evidence. A later predictive training experiment requires its own design and matched comparisons.

## Discovery and status

Four independent read-only reviews covered the historical mechanistic experiments, original MANTRA source history, artifact provenance and VIPER plan structure. Verified evidence and raw source locators are written above. Work completed so far: repository and HF manifest searches, live GCS manifest verification, GO-CAM archive checksum and eCLIP member checksum review. The remaining tasks are full source recovery and native VIPER stage implementation/execution plus the audit reports. No GPU training, production graph change or external expression-response import has occurred.
