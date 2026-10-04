# Closing the perturbation-identity contract

> Implementation update: the approved design, including the curated non-Joung GRN, has now been tested. See [the complete 16-arm results and verified source receipts](IDENTITY_MIGRATION_RESULTS.md). This document preserves the original design discussion; it is not the current score report.

This document records a design decision, not a completed numerical experiment. The objective is a coherent, reproducible identity with competitive HOLD performance. Small TUNE changes are not treated as a veto on structural cleanup. FIT remains the only source of fitted response supervision; controls, response210 basis, donor responses, decoder and gene shift retain their existing contracts.

## What the latest graph test actually established

Run 36347316885 was an adapted Exphormer-style probe, not a faithful reuse of the earlier GAT-Hybrid port or the complete released TxPert ExphormerMG configuration. It used physical PPI and signed Joung edges instead of the released STRING/GO top20 construction; omitted expander edges and the auxiliary local GAT branch; used an external Family144 node descriptor instead of the released learned node table; and pretrained a 32-D graph output against coefficient targets before freezing it for MIL student training. Native aggregation/operator checks passed, but forward/gradient parity against the author module was not established. Negative results apply to that probe, not to heterogeneous graphs generally.

The earlier local GAT-Hybrid-style port and its query-gate correction are separate implementations. Any new TxPert-based test must name the actual upstream module/configuration, reuse the port rather than silently substitute another architecture, verify unchanged forward/gradient behavior, and document intended interface or gate corrections separately. Source substitutions do not constitute a literal reproduction of the paper's full predictor.

## What fusion_no_ag at HOLD 0.588050241 contains

Unique non-graph inputs: full GO PCA 256, ESMC PCA 256, 64 RNA-focused HGNC-family annotation columns, and 147 RNA-focused Reactome columns. These are not the full HGNC/Reactome annotation catalogs.

Each modality has a learned projector to 256 dimensions. Masked learned attention pools the available modalities, followed by residual fusion. The encoder trained 180 FIT-only epochs to place perturbations with similar observed FIT gene-response profiles near one another (top 96 response neighbors; the saved protocol has all weights).

The resulting 256-D vector was frozen, then passed through FIT response-coefficient ridge and PCA 144. Frozen physical interaction 32 was appended, giving 176 inputs to the epoch 16 MIL student. The MIL loss did not backpropagate into the frozen fusion encoder.

The whole stack scored TUNE 0.359344051 / HOLD 0.588050241. This is 0.001118902 below the pre-tranche HOLD 0.589169143 and0.002205442 below the selected PPI-source candidate0.590255683. It is a promising cleanup starting point. It is not a result for a wholly unified identity: the old Family64 similarity term and teacher conditioning remained active.

## Proposed source ownership

| Component | Source ownership |
|---|---|
| Non-graph encoder | Protein sequence/ESM; gene-family/domain/localization annotations excluding any GO columns assigned to the graph; Reactome annotations. AlphaGenome, when included, remains five separately identified assay modalities. |
| Heterogeneous graph encoder | Physical PPI, GO-derived relationships, CORUM/ComplexPortal co-complex relationships, and curated non-Joung DoRothEA/CollecTRI GRN with explicit edge types and source provenance. Start from the actual pinned TxPert graph module/port; document RICO source substitutions. |
| Excluded independent inputs | PPI PCA append or diffusion copy alongside a PPI graph; separate GO PCA when GO is assigned to graph edges; mixed PPI/Joung/family-restart descriptors; RNA imputation through a second opaque shared embedding. |

This source allocation is a proposed clean closure design, not a claim it already achieves 0.588050. Moving GO out of the tested non-graph arm requires retraining. Semantic correlation between different biological resources is expected; duplicate ingestion or unrecorded reuse of the same artifact is the defect to remove. Deduplicate repeated endpoint records within each relation and retain multi-source provenance instead of claiming independent experimental evidence for repeated database records.

## One identity contract

Resolve identifiers against a global canonical registry before restricting the graph universe. Both branches must use the same perturbation ordering, coverage masks, source revisions and FIT-fitted transforms.

Let n_i be the non-graph embedding and g_i the graph embedding. Their shared biological representation is b_i = Fuse(n_i, g_i). Distinct learned heads may consume b_i for the student query, teacher biological conditioning, and any retained biological-similarity term. All heads must consume the same frozen version of b_i. The privileged FIT response-cell embedding in the teacher remains a separate, intentional information source; it does not imply observed-response identity at deployment.

The final identity must have no hidden fallback to the previous Family64 source mixture. The frozen control-state predictor remains outside this identity migration, as requested.

## Bounded route to closure

1. Treat the 0.588050 clean-fusion construction as a useful reference, not a discarded idea. Record its residual legacy dependencies explicitly.
2. Validate the actual TxPert port before assigning a new architecture result to it. Keep the original documented sparse-edge policy, relation handling, local-message/expander configuration where applicable, normalization and initialization visible. Changes to each are explicit.
3. Build the proposed source-owned two-branch identity. Preserve the useful FIT response-neighbor initialization; train its final geometry using FIT coefficient reconstruction and self-excluded donor retrieval, rather than relying only on an unrelated narrow auxiliary graph bottleneck.
4. Freeze one biological-encoder artifact. Rebuild teacher conditioning/keys and student against that version, and derive any retained biological-similarity head from it. The response basis, donor values, decoder and controls stay fixed.
5. Compare a clean non-graph identity with the same system plus graph context. Use short matched runs and paired seeds to assess robustness. Report HOLD for every arm. Select a coherent architecture with competitive performance; do not describe small metric differences as a scientific rejection of the design.

The response-supervised encoder, teacher and student are separate fitted stages in this proposal. Their training schedule must explicitly avoid changing the biological encoder after freezing teacher keys without rebuilding the affected dependent models. End-to-end fine-tuning is an optional later intervention, not a prerequisite for a consistent source/identity contract.
