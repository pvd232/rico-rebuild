# Shared biological identity: implementation and measured results

> Follow-up: [learned-fusion closeout](FUSION_CLOSEOUT_RESULTS.md) preserves the original 0.588050 source support, tests learned similarity and actual joint fine-tuning, and records all 18 new arms. No promotion.

The source-owned identity and its dependent teacher/student were implemented and tested through GitHub Actions on **mantra-rico-l4, NVIDIA L4**. Sixteen experimental arms completed. Every completed arm has a fresh-process replay with maximum array error **0.0**, and all published Viper files were verified.

**No new production candidate is promoted.** The frozen reference remains HOLD **0.590255683**. The final TUNE-selected, aligned similarity-head arm reaches **0.564601836**. The main measured regression comes from replacing the biological donor-similarity geometry; changing teacher conditioning alone preserves performance.

## Evaluation and fixed contracts

All numbers below use the already adopted **historical_treated_current_controls_v1** population. The response basis, FIT donor values/targets, decoder, cluster control predictor, ctrl19/control20 and gene-shift regression are fixed. No Step03 calibration is added here, so Step02 and Step03 PD are equal.

These scores must not be subtracted from the original 0.574751 freeze as though only the identity changed. That older score used a different evaluation population and predates other accepted stack changes. The same-population historical endpoint is 0.608486435; the current reference's remaining gap is 0.018230752. This tranche recovers none of that gap in an eligible clean model.

The reference config is [frozen_direct_mil_ppi_only_source_candidate_2026-09-27.json](../../../archive/configs/frozen_direct_mil_ppi_only_source_candidate_2026-09-27.json). Canonical checkpoint and prediction arrays replayed exactly before the experiments. Numerical work ran only in Actions on the L4.

## Source ownership and rebuild status

| Input | Branch and representation | What was rebuilt or reused |
|---|---|---|
| Physical PPI | Graph only; one merged relation, top20 incoming | Reused hash-verified globally resolved BioGRID, IntAct, HuRI, APID and ComPPI endpoint artifacts with raw-source receipts; rebuilt the target graph. No separate PPI PCA append. |
| GO | Graph only; annotation-Jaccard top20 relations | Rebuilt annotations from pinned UniProt TSV files. Functional similarity is not labeled physical interaction. No second GO feature block. |
| CORUM | Separate co-complex graph relation | Rebuilt from pinned raw CORUM complexes, globally resolved; complexes of 2–200 globally identified members. |
| ComplexPortal | Separate co-complex graph relation | Reused verified globally resolved endpoint records; kept out of the physical-interaction relation. |
| Curated non-Joung GRN | Directed activation, repression and unsigned graph relations | Reused pinned DoRothEA/CollecTRI merged edge artifacts with producer provenance. These were not freshly re-downloaded or inferred from RICO responses. No Joung prior. |
| Sequence | Non-graph, ESMC300M, 960 columns | Reused verified pretrained ESM embeddings only when the newly resolved sequence matched exactly. Sixteen restricted-alias assignments were removed; 18 rows in total remain explicitly missing. No blanket claim of fresh ESM inference. |
| Gene families | Non-graph, 676 columns | Rebuilt full HGNC gene-group memberships from the raw complete-set receipt; no RNA-only subset. |
| Domains | Non-graph, 2,467 columns | Rebuilt Pfam memberships from UniProt TSV annotations; no duplicate InterPro block. |
| Localization | Non-graph, 6 columns | Rebuilt ComPPI compartment annotations from the pinned localization file. |
| Reactome | Non-graph, 1,680 columns | Rebuilt all human pathway-membership annotations from the pinned NCBI2Reactome file; no RNA-only subset. |

Identifiers were resolved against the full HGNC catalog before restriction to the 2,057 perturbations: 1,427 FIT, 357 TUNE and 273 HOLD. The graph covers those 2,057 nodes; it is not a full-genome message-passing graph.

There is one ingestion path per fact type, not complete independence of biological evidence or database brands. UniProt supplies distinct sequence, GO and Pfam fields. ComPPI supplies separate interaction-endpoint and localization files. Provider overlap on a PPI pair is merged into one edge; provider count is used for deterministic top20 ranking and is **not** interpreted as independent experimental replication. GO cellular-component annotations and localization, or CORUM and PPI, may still describe related biology. No raw fact block is silently reintroduced through an extra cached composite embedding.

The source-owned MIL arms consume no previous biological Family64/Family144, mixed PPI/Joung descriptor, AlphaGenome or physical-PPI append. The user's frozen **control predictor retains its own original inputs**; this is explicitly outside the identity migration.

See the complete [source registry](../../../archive/reports/direct_mil_gap/identity_migration/sources_v1/source_registry.json), [source receipts](../../../archive/reports/direct_mil_gap/identity_migration/sources_v1/source_receipts.json), and [sequence mapping](../../../archive/reports/direct_mil_gap/identity_migration/sources_v1/sequence_mapping.json).

## What the TxPert comparison actually tests

The pinned upstream is valence-labs/TxPert commit `08d82eea86746b044cf7531f4ec8c5f60e1cb73f`. The checksum-verified author Exphormer class/function bodies were executed without rewriting their forward methods. The port retains four 128-D layers, two heads, dropout0.1, the local physical GATv2, self/reverse edges and degree3 expander edges.

Forward and parameter/input-gradient checks against the original author node-table interface passed exactly. The additive native-torch scatter adapter passed a separate dense-oracle check. FIT-only batch-statistic isolation was checked. The RICO adaptations are explicit: the non-graph feature trunk replaces the learned node-ID table; RICO relation sources replace original graph data; batch statistics use FIT rows; an explicit gated fusion and RICO reconstruction/retrieval or response-neighbor objective replace the paper's cell predictor. This is a checked reuse of its graph operators, not an exact reproduction of the complete TxPert experiment.

The two neural graph recipes were negative. That does not establish that heterogeneous graphs are intrinsically unsuitable. The later **linear graph-profile** arms use typed adjacency profiles with a learned ridge projection; those are graph-derived representations, not GNN or TxPert results.

## All completed arms

| Arm | Shared identity across all consumers? | Student retrained? | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Δ HOLD vs 0.590256 |
|---|---|---|---:|---:|---:|---:|
| Frozen PPI-source reference | No; documented legacy paths | No | 0.367611519 | 0.590255683 | 0.590255683 | 0 |
| Neural non-graph; reconstruction + retrieval | Yes | Yes | 0.314170550 | 0.515316816 | 0.515316816 | -0.074938867 |
| Neural TxPert graph; reconstruction + retrieval | Yes | Yes | 0.277229422 | 0.458279062 | 0.458279062 | -0.131976621 |
| Linear non-graph; response64 | Yes | Yes | 0.347252460 | 0.552293876 | 0.552293876 | -0.037961807 |
| Linear graph profiles + non-graph; response64 | Yes | Yes | 0.351836830 | 0.564392030 | 0.564392030 | -0.025863653 |
| Neural non-graph; response-neighbor loss + ridge64 | Yes | Yes | 0.327365747 | 0.529312660 | 0.529312660 | -0.060943022 |
| Neural TxPert graph; response-neighbor loss + ridge64 | Yes | Yes | 0.310617867 | 0.499926405 | 0.499926405 | -0.090329278 |
| Diagnostic: new student input only | No: diagnostic hybrid | Yes | 0.362190926 | 0.582232635 | 0.582232635 | -0.008023048 |
| Diagnostic: new student + similarity | No: diagnostic hybrid | Yes | 0.353331161 | 0.564340077 | 0.564340077 | -0.025915606 |
| Diagnostic: new student + teacher | No: diagnostic hybrid | Yes | 0.361820216 | 0.583494550 | 0.583494550 | -0.006761133 |
| Diagnostic: new teacher only | No: diagnostic hybrid | Yes | 0.367616610 | 0.590482631 | 0.590482631 | +0.000226948 |
| Common predicted-response PCA64 | Yes | Yes | 0.339879934 | 0.544023557 | 0.544023557 | -0.046232126 |
| Common predicted-response PCA176 | Yes | Yes | 0.345817890 | 0.562283924 | 0.562283924 | -0.027971759 |
| Shared identity, unstandardized64 similarity; frozen student | Yes | No | 0.352807133 | 0.564638063 | 0.564638063 | -0.025617620 |
| Shared identity, coefficient metric; frozen student | Yes | No | 0.347328037 | 0.558457592 | 0.558457592 | -0.031798091 |
| Shared identity, decoded-gene metric; frozen student | Yes | No | 0.348666404 | 0.560307325 | 0.560307325 | -0.029948358 |
| Shared identity, unstandardized64 similarity; retrained student | Yes | Yes | 0.352807560 | 0.564601836 | 0.564601836 | -0.025653847 |

The first two neural arms used a common176 identity, teacher10 and student16. The next four arms used a common64 identity, original64-D teacher conditioning and a64-D student input layer. Source standardization and response supervision use FIT only. The ridge penalty was fixed at20 times each block's width. Linear graph profiles add the graph-only information to the non-graph inputs; their +0.012098154 HOLD contrast does not isolate message passing.

The component diagnostics deliberately retain named legacy consumers and are **not deployment candidates**. The two prediction-PCA arms change the final identity geometry at fixed clean source blocks. The final three frozen-student metric counterfactuals retain one common64 identity and derive explicit similarity heads from its FIT-fitted projection state. Their best TUNE head was then used in aligned student retraining. No old biological embedding enters those heads.

## Measured regression decomposition

A matched cumulative path, changing consumers rather than silently attributing the whole regression to a source:

| Change in order | HOLD PD | Increment |
|---|---:|---:|
| Frozen reference | 0.590255683 | — |
| Diagnostic: new student input only | 0.582232635 | -0.008023048 |
| Diagnostic: new student + similarity | 0.564340077 | -0.017892558 |
| Linear graph profiles + non-graph; response64 | 0.564392030 | +0.000051953 |

Replacing the student descriptor here also changes its width from176 to64 and deterministically initializes the new first layer. The -0.008023048 is therefore an **input-construction effect including width/initialization**, not a pure information-content estimate.

Adding the new similarity representation after that costs **-0.017892558**. Rebuilding teacher conditioning after both changes adds only **+0.000051953**. Together these account exactly for the fully clean linear-graph arm's **-0.025863653** regression.

The teacher-only diagnostic scores **0.590482631**, +0.000226948 versus reference. With the new student but old similarity, rebuilding the teacher moves HOLD from0.582232635 to0.583494550 (+0.001261915). Replacing similarity then loses0.019102520. The differing conditional effects demonstrate interaction; the teacher is not the main failure in this panel. The tiny teacher-only gain has not been seed-confirmed and does not justify promoting a hybrid.

The first neural encoders also compressed the identity: stable rank approximately5–6. The graph encoder's TUNE retrieval coefficient correlation fell from0.584651 at update20 to0.493894 at update120 as FIT improved. We stopped that recipe, tested regularized fusion and response-neighbor supervision, then localized the remaining regression. Wider prediction PCA and three response-weighted metric heads did not restore the reference.

## Diagnostics and legality

Every arm's [machine-readable record](../../../archive/reports/direct_mil_gap/identity_migration/all_arm_accounting.json) contains FIT/TUNE coefficient correlation, TUNE PD, both HOLD PD fields, query-only HOLD, FIT teacher alignment, identity/query stable rank and pair cosine, donor entropy/effective count/top1/top10 concentration, family/response logit statistics, independent loss terms and training history where retrained. Privileged TUNE teacher alignment is null because no TUNE response-cell teacher is constructed.

Every arm records FIT-used-for-fitting=yes, TUNE-used-for-selection-only=yes, FIT+TUNE-refit=no, and per-arm HOLD-response-truth-access-before-prediction-freeze=no. Frozen-head arms reuse a FIT-fitted upstream checkpoint. Prediction hashes are frozen before each evaluation stage loads HOLD truth. These are **continuing investigative diagnostics**, not a claim that HOLD has remained unseen throughout the historical investigation. Adaptive follow-ups were motivated by the recorded TUNE and component diagnostics; all completed HOLD arms are reported.

We did not spend paired-seed repeats on the clean candidates because their losses are large in both TUNE and HOLD. No calibration, control-state retraining or response-population changes were used to hide the identity regression.

## Provenance, failures and disposition

Full source commits, Actions IDs, Viper snapshots, input/checkpoint hashes and HOLD-prediction hashes are in the [investigation manifest](../../../archive/configs/direct_mil_identity_migration_investigation_2026-09-27.json) and the records below. Every published snapshot has all-file verification.

- [36354176239](https://github.com/pvd232/rico-rebuild/actions/runs/36354176239): `fa10b5f90749cbe0322d60c9aee271b7d431c884`; Viper `53f6b760e3d12032aa5ea744699fe40944a0c11ef9e1a40a89d42ed74a039ccc`; [cloud receipt](../../../archive/reports/direct_mil_gap/identity_migration/sources_v1/cloud_results.ref.json).
- [36354635190](https://github.com/pvd232/rico-rebuild/actions/runs/36354635190): `a5607ad0fbddaebb98605ffb011deec8723e3b37`; Viper `fa8e26dee1b1ea6b442134eb87c043f99718d366c50fb6f4bb65ceac85a389d9`; [cloud receipt](../../../archive/reports/direct_mil_gap/identity_migration/36354635190-1/cloud_results.ref.json).
- [36355121351](https://github.com/pvd232/rico-rebuild/actions/runs/36355121351): `49275ddeffdd705a351fa212105c45e088c24674`; Viper `c2c0510a147f51a92d8e292442990d449e961ef0f387eeeff998a6031a25c343`; [cloud receipt](../../../archive/reports/direct_mil_gap/identity_migration/36355121351-1/cloud_results.ref.json).
- [36355424251](https://github.com/pvd232/rico-rebuild/actions/runs/36355424251): `44786677cc2073508ee792cf2b664ec9bed24816`; Viper `265e12baff99201e32718299d41c9f95ec6c874bf1025d9ca42b76186a15099c`; [cloud receipt](../../../archive/reports/direct_mil_gap/identity_migration/36355424251-1/cloud_results.ref.json).
- [36355561114](https://github.com/pvd232/rico-rebuild/actions/runs/36355561114): `746259c91ec5bd28d1e9fac35bede7199de4fe89`; Viper `e0a9ed5d8ec29b83132cb6b9c88b0f10fdf30fe97913908731dc90a14d3310cf`; [cloud receipt](../../../archive/reports/direct_mil_gap/identity_migration/36355561114-1/cloud_results.ref.json).
- [36355721949](https://github.com/pvd232/rico-rebuild/actions/runs/36355721949): `385fda635d7a518e6741f798a4da9ffb0cdcbacf`; Viper `aedb5a2eb9b82c2d0e1c7f6dcae2420adc6683995ae41fbe7aa884ff1710ff43`; [cloud receipt](../../../archive/reports/direct_mil_gap/identity_migration/36355721949-1/cloud_results.ref.json).

Run36354561102 failed before training because the isolated PyG runtime lacked psutil. Run36355424251 completed all four diagnostic fits, HOLD evaluation and exact replay, then failed only when copying code into a missing output directory. [Publication recovery36355721962](https://github.com/pvd232/rico-rebuild/actions/runs/36355721962) archived those unchanged results and the original executed source, without retraining. Both failures remain visible.

The current frozen candidate/config is unchanged. The clean source builder, graph port, common-identity harness and diagnostics are retained as research assets. The remaining problem is to reconstruct a competitive biological similarity geometry from those explicit sources, including its topology-derived information and regularization; more epochs or switching teacher conditioning alone does not answer it. No claim is made that this particular clean embedding has retained performance.
