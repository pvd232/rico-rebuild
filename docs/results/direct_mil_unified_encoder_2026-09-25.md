**Subsequent correction:** The raw-prior conclusion below is superseded by [the failure diagnosis](unified_encoder_failure_diagnosis_2026-09-25.md). A verified unsupported-feature preprocessing defect was corrected without retraining, increasing raw-prior HOLD from 0.494579 to 0.551124. Historical results below are retained unchanged for provenance.

The bounded unified-identity campaign completed on **mantra-rico-l4-regular-2**: 27 new fits, three student seeds, fixed checkpoints at epochs 8/16/32, and all requested arms available. The TUNE-selected candidate is **aligned_legacy@16**, with **0.574701 mean HOLD Pearson Delta** versus **0.572061** for the original reference. The fixed canonical seed scores **0.574751 HOLD**. The 0.62 target was not reached.

The frozen candidate still uses Family64 + PPI112 with its separate Family64 similarity term. None of the new unified replacements qualified. This result does not deliver a performance-preserving architectural unification. The checkpoint is frozen as an experimental candidate; the production branch and original production freeze are unchanged.

**Selection and uncertainty**

Each arm's epoch was chosen by greatest mean TUNE across seeds 123460, 123461 and 123462. A replacement needed higher mean TUNE than the original reference and at least two matched-seed TUNE wins. Selection was written before opening HOLD truth for this panel. The canonical artifact seed was fixed at 123460.

Aligned legacy improved mean TUNE by only **0.000112**, with 2/3 seed wins. Mean HOLD improved **0.002640**, with 3/3 seed wins. Its descriptive crossed seed/perturbation bootstrap 95% interval is **[-0.000300, 0.005801]**. The gain is modest and uncertain. These intervals exclude model-selection uncertainty; HOLD has been observed repeatedly in development and is not an independent test. Student seeds vary, while teacher and split are fixed.

| Arm | TUNE-selected epoch | Mean TUNE | Mean HOLD ± seed SD | HOLD difference vs original |
|---|---:|---:|---:|---:|
| Original reference | 8 | 0.347694 | 0.572061 ± 0.000535 | +0.000000 |
| Aligned legacy | 16 | 0.347806 | 0.574701 ± 0.001042 | +0.002640 |
| Raw biological priors + MLP | 8 | 0.303989 | 0.494579 ± 0.005036 | -0.077482 |
| GenePT + MLP | 8 | 0.297964 | 0.483219 ± 0.005629 | -0.088842 |
| GenePT + PPI | 32 | 0.309511 | 0.506906 ± 0.006131 | -0.065155 |
| GenePT + heterogeneous graph | 32 | 0.309636 | 0.522866 ± 0.000222 | -0.049195 |
| Full AlphaGenome + MLP | 8 | 0.195207 | 0.309418 ± 0.004988 | -0.262643 |
| Full AlphaGenome + PPI | 16 | 0.284161 | 0.468448 ± 0.008293 | -0.103613 |
| Full AlphaGenome + GenePT + PPI | 16 | 0.298522 | 0.493184 ± 0.008096 | -0.078877 |
| AlphaGenome PCA64/block + PPI | 32 | 0.288336 | 0.458465 ± 0.008505 | -0.113596 |

At the matched eight epochs, aligned legacy scored 0.571782 HOLD, a **0.000279 loss** versus the original reference. Its 16-epoch gain therefore cannot be attributed solely to aligning training with inference; additional training and checkpoint selection are part of the intervention. At 32 epochs its TUNE declined to 0.346694 and HOLD to 0.573767.

| Canonical candidate seeds | TUNE | HOLD | Paired HOLD gain |
|---|---:|---:|---:|
| 123460, fixed artifact seed | 0.347989 | 0.574751 | +0.002115 |
| 123461 | 0.348011 | 0.573635 | +0.002057 |
| 123462 | 0.347419 | 0.575716 | +0.003747 |

**Full AlphaGenome vectors versus compression**

The primary test used all 138,752 spatial/track coordinates from the four selected AlphaGenome blocks: RNA 81,920; TF 39,168; histone 1,280; ATAC 16,384. The implementation applies log1p, FIT-only normalization, and a separate learned D→128→64 MLP per modality, followed by fusion. It does not spatially pool the vectors. The protocol's literature table used the loose phrase “track summaries”; the actual features and executed implementation are full output-track vectors, not AlphaGenome internal token embeddings or STRAND tokens.

The comparator fits PCA64 independently to each of the same normalized FIT blocks, with no whitening or post-PCA standardization. Retained variance was 67.32% RNA, 74.86% TF, 88.07% histone and **34.12% ATAC**. Low retained variance alone does not establish loss of task-relevant signal.

| Full AG + PPI minus PCA AG + PPI | TUNE difference | HOLD difference | HOLD seed wins | Descriptive crossed 95% interval |
|---|---:|---:|---:|---|
| Matched epoch 8 | -0.002016 | +0.005525 | 3/3 | [-0.006404, 0.017794] |
| Separately TUNE-selected epochs 16 vs 32 | -0.004175 | +0.009983 | 3/3 | [-0.011646, 0.031658] |

At matched epoch 32, full AG scores **0.458004 HOLD** versus **0.458465** for PCA, reversing the mean difference to **-0.000461**. The early full-vector advantage is therefore not consistent across the fixed training checkpoints.

Full vectors preserve the available information and were the appropriate primary feature test. This experiment does **not** establish that the learned full-vector encoder generalizes better than PCA. Neither version is competitive with the existing model. The full PPI arm has 18,060,545 parameters versus 333,057 for PCA, approximately 54 times as many, with only 1,427 FIT perturbations. Thus the comparison changes model capacity as well as compression. A learned bottleneck is not by itself a guarantee of sample-efficient use of the raw spatial signal.

**What the graph and fusion comparisons establish**

At matched epoch 8, GenePT + PPI improves HOLD over GenePT + MLP by **0.018903** (3/3 seeds; descriptive interval [0.000679, 0.038209]). Graph versus MLP also adds parameters, so this is not a topology-only comparison. Adding the other relation branches improves over GenePT + PPI by **0.011072** at epoch 8 (2/3 seeds), and **0.015960** at epoch 32 (3/3; interval [-0.001413, 0.033106]). The heterogeneous model reaches 0.522866 HOLD, still 0.049195 below the original reference.

Adding GenePT to full AG + PPI helps: +0.034683 HOLD at epoch 8, and +0.024736 at their common selected epoch 16 (3/3 seeds for both). But AG + GenePT + PPI remains below GenePT + PPI alone at both those matched epochs. The source modalities are not interchangeable, and extra biological information does not automatically improve transfer.

All new encoders produce one 128D identity used in both the student query and donor-identity cosine. There is no fixed Family64 bypass, PPI append, or response-seeded graph in those arms. The frozen teacher keys, coefficient memory, decoder and control shift remain unchanged. The score is 5×query/teacher cosine + 4×identity cosine; training uses that same score, excludes self-donation, and propagates through both query and FIT donor identities.

The legacy Family64 descriptor is already response-supervised. Replacing it with external features changes the inductive bias and removes its fitted response geometry. This bounded experiment rejects these replacement implementations under the fixed teacher/head/objective; it does not demonstrate that unification or heterogeneous graph learning is generally ineffective.

**Training and representation diagnostics**

The following statistics are at each arm's TUNE-selected epoch, averaged across seeds. Representation rank and cosine were measured on FIT identities only. They do not diagnose unseen-query collapse.

| Arm | Parameters | Last-epoch training loss | FIT identity stable rank | FIT identity mean pair cosine | Query-only HOLD |
|---|---:|---:|---:|---:|---:|
| Aligned legacy | 144,769 | 0.2541 | 20.416 | 0.018 | 0.534435 |
| Raw biological priors + MLP | 1,410,433 | 0.2254 | 9.024 | 0.035 | 0.475628 |
| GenePT + MLP | 362,945 | 0.4283 | 7.760 | 0.067 | 0.476804 |
| GenePT + PPI | 446,017 | 0.3522 | 5.905 | 0.059 | 0.506486 |
| GenePT + heterogeneous graph | 578,625 | 0.2381 | 7.508 | 0.040 | 0.510620 |
| Full AlphaGenome + MLP | 17,977,473 | 0.4572 | 6.091 | 0.080 | 0.350412 |
| Full AlphaGenome + PPI | 18,060,545 | 0.5328 | 3.169 | 0.187 | 0.470005 |
| Full AlphaGenome + GenePT + PPI | 18,274,113 | 0.4595 | 4.155 | 0.133 | 0.492332 |
| AlphaGenome PCA64/block + PPI | 333,057 | 0.4033 | 4.892 | 0.146 | 0.462598 |

Raw-prior MLP and heterogeneous GenePT achieve lower logged training loss than aligned legacy, despite much worse unseen-perturbation performance. This is consistent with a generalization or retrieval-geometry problem; inability to reduce FIT loss alone cannot explain their failure. Their FIT vectors are not constant. The AG arms also retain variation, but with lower effective rank and weaker teacher alignment. These observations are not a causal diagnosis of oversmoothing.

The saved query-only counterfactual removes the identity cosine at inference without retraining. It does not rescue the strongest new models: heterogeneous GenePT drops from 0.522866 to 0.510620 HOLD. AG + MLP improves from 0.309418 to 0.350412 but remains far below the reference. This diagnostic was not eligible for selection.

**Canonical literature and graph scope**

The supplied TxPert v1 Appendix A GAT-Hybrid mechanism is implemented as a GATv2 branch per relation, node-conditioned channel softmax, weighted fusion and final MLP. Shared external feature encoders, one layer, our five relation channels and the MIL objective are documented adaptations. This is not a reproduction of TxPert's full prediction model or its Exphormer-MG alternative. GenePT is used as a fixed semantic node descriptor; AdaPert's adaptive node selection and STRAND's sequence-token attention/transport are not implemented or claimed.

| Relation | Directed edges before self loops | Source and meaning |
|---|---:|---|
| PPI-union | 185,432 | Corrected physical PPI sources; 92,716 undirected edges |
| GRN | 3,005 | External Joung TF intervention → target magnitude links |
| Reverse GRN | 3,005 | Separate reversed message channel |
| GO | 39,155 | Official TxPert GO graph, positive incoming top-50 links restricted to the catalog |
| DepMap | 63,178 | Official 24Q4 v1 gene-effect profiles; positive top-20 coessentiality, symmetric union |

Graph attention uses binary edge membership; original GO/DepMap scores remain provenance, not direct attention weights. GRN magnitude links are unsigned. DepMap correlations use pairwise-complete observed cell lines without imputation.

The graph includes only 2,057 target genes, not the design's broader context universe. Restricting the physical PPI graph removes context neighbors from 2,045 targets and increases isolated targets from 8 in the source graph to 43. GRN incoming coverage is sparse in this universe. Consequently this does not test the full contextual graph proposed in the design specification.

**Targeted audits and remaining hypothesis**

The saved-prediction support diagnostic found that reweighting TUNE/HOLD neighborhood-support bins did not explain the earlier identity-loss-weight ranking reversal. Some text gains concentrate in weakly anchored HOLD targets, but the corresponding TUNE evidence is inconsistent. There is no supported promotion rule based on those bins. The earlier response graph used top-four cosine neighbors of PPI spectral descriptors; this panel used literal physical PPI-union edges.

The CORUM source audit found a specific representation constraint: the builder sorts eligible complexes by ascending in-catalog membership count, takes the first 128, and obtains only **95 distinct membership patterns covering 214 genes**. All 555 eligible columns, or their 425 distinct membership patterns, cover **974 genes**, adding 760. Exact source replay reproduced the current artifact. Current masked-out rows are all zero. Historical Family64 normalizes those zeros along with every FIT row, whereas the new masked encoder normalizes only covered FIT rows; this is another difference in the raw-prior comparison.

The remaining hypothesis is that generalization depends on preserving a transferable response geometry while learning a single identity, and on avoiding needless loss of external-prior coverage. Simply replacing that geometry with a larger raw-feature model has failed here. CORUM coverage correction is a concrete future preprocessing candidate, with no demonstrated score gain yet. No extra training was launched after observing this panel.

**Freeze, verification and provenance**

The candidate is pinned in `archive/configs/frozen_direct_mil_unified_encoder_candidate_2026-09-25.json`. It records the original upstream freeze, precise score, epoch, fixed seed, checkpoint hash, cloud path and replay receipt. Its selection scope is this panel; it is not claimed to be the highest TUNE configuration over all historical experiments. No HOLD-based model substitution occurred in this panel.

- Run: [36160635802](https://github.com/pvd232/rico-rebuild/actions/runs/36160635802), completed successfully on NVIDIA L4.
- Executed source commit: `95187fabb09db342ab848f5c9c77c2a9c8eb4f2a`.
- Selected checkpoint SHA256: `3a64a2580ed159a0297767a509cf985fa16bfc54c81d4feeda42cbf8e2afb8e1`.
- ViperCloud revision: `42d50112b7887b1e94166b16691a3846295918b74cfc802644f0cfd13bcc5b69`.
- Cloud path: `experiments/direct_mil_press_graph/36160635802/selected.pt`. The historical path prefix is retained by the publisher.
- All 469 cloud files, totaling 6,175,258,839 bytes, were verified. These include inputs, feature preprocessing, code, checkpoints, identities and predictions.
- Fresh-process replay gave maximum absolute error **0.0** in all 14 checks, including FIT identities/queries and TUNE/HOLD coefficients, gene predictions and query-only counterfactuals.
- Dense-reference attention values/gradients, directed message flow, isolated nodes, self-donation exclusion, missingness masks and end-to-end gradient flow passed the recorded numerical review. Single-relation channel softmax and the unused student weight head have expected zero gradients.

The companion JSON contains all 84 checkpoint evaluations, selection policy, manifests, per-seed metrics, diagnostics, and post-evaluation pairwise contrasts. Bootstrap comparisons are descriptive and unadjusted for multiple comparisons. The support and CORUM audits and DepMap/GO receipts are saved alongside this report.
