**Subsequent causal finding:** The initial normalization conclusion in this audit is superseded by the support-mask intervention. FIT-zero gene-family/CORUM coordinates were amplified at inference and multiplied by untrained random MLP weights. Zeroing only these coordinates raised raw-prior HOLD from 0.494579 to 0.551124 with exactly unchanged FIT predictions. See `unified_encoder_failure_diagnosis_2026-09-25.md` and `unified_raw_prior_inference_repair_2026-09-25.json`. The attention findings below remain valid.

Implementation audit of the executed unified identity panel, source SHA256 `68bae69f17c20a008d979201533af5abe314414ff582bab2388a9a60bbf233e3`.

The experiment establishes failure of a particular *distilled retrieval replacement*, not failure of unified biological graph prediction. The score remains two similarities with fixed weights: `5 cos(student(z_query), teacher_key_j) + 4 cos(z_query, z_j)`. Teacher keys, donor response values, response decoder, and predicted control shift are frozen. All predictions are convex combinations of donor response coefficients plus the existing shift. The node encoder is trained end to end with this readout, but the entire prediction system is not retrained end to end.

**Executed mechanism and code pointers**

All pointers are to `direct_mil_unified_encoder_panel.py` unless otherwise named. Each observed modality passes through D→128 GELU LayerNorm→64; missing modalities are zeroed before and after their block, with a presence indicator. Concatenated blocks pass through a 128D fusion MLP (lines 105–127). Graph arms then apply one GATv2 head and one graph layer per relation, including one self loop, followed by a shared projection, channel softmax, weighted sum and MLP (78–96, 128–135). There is no explicit identity residual around message passing. The learned identity feeds both the student query and the donor-identity cosine (139–148, 365–384). Graph topology is restricted to 2,057 perturbation targets (183–187; assets 133–155), with no broader context nodes. PPI uses literal target-induced physical PPI, not the previous top-four spectral-neighbor response graph.

Training recomputes all node embeddings for every minibatch. FIT donor z vectors remain differentiable; self-donation is excluded at the final retrieval softmax. There is no donor detach, no cached stale train-time graph embedding, no normalization fit on TUNE/HOLD, and no graph response-label initialization in the executed source. Input statistics fit observed FIT nodes (195–216); replay reuses saved statistics (198–200). These source checks and existing attention numerical tests do not show a broken gradient or indexing implementation.

The loss is raw coefficient MSE + 0.2×coefficient correlation loss + teacher cosine loss (471–525). Batch size 128, AdamW 1e-3, weight decay 1e-4, clip 5, 32 epochs and TUNE checkpoints 8/16/32 are inherited/fixed. There is no schedule, source-encoder pretraining, direct graph response head, pretrained-geometry initialization, or teacher adaptation. Full AlphaGenome features enter generic dense matrices and contribute approximately 18M parameters for 1,427 FIT perturbations; coordinate-specific linear weights do not encode sequence locality or translation sharing. This is not a STRAND token encoder.

**What the training statistics actually support**

Numbers below are means across the three fixed seeds at the same epoch 32. Logged training loss is mean minibatch train-mode loss, not a held-out FIT performance estimate.

| Arm | Training loss | Teacher identity loss | TUNE Pearson Delta | HOLD Pearson Delta |
|---|---:|---:|---:|---:|
| Aligned legacy | 0.18245 | 0.10611 | 0.34669 | 0.57377 |
| Raw prior MLP | 0.11408 | 0.05227 | 0.29975 | 0.48887 |
| GenePT MLP | 0.20232 | 0.13190 | 0.29575 | 0.48377 |
| GenePT PPI | 0.35224 | 0.27159 | 0.30951 | 0.50691 |
| GenePT heterogeneous | 0.23813 | 0.16865 | 0.30964 | 0.52287 |
| Full AG MLP | 0.14933 | 0.08509 | 0.19256 | 0.31071 |
| Full AG PPI | 0.37994 | 0.29764 | 0.27836 | 0.45800 |

Raw-prior and AG MLP fit this training objective *better* than legacy while generalizing substantially worse. This rejects a generic explanation that the replacement models simply did not learn or receive task gradient. AG MLP loss falls 0.45715→0.14933 from epochs 8→32 while TUNE falls 0.19521→0.19256 and HOLD is effectively flat 0.30942→0.31071. Raw-prior loss falls 0.22540→0.11408 while TUNE falls 0.30399→0.29975 and HOLD falls 0.49458→0.48887. These are memorization/transfer-gap patterns, not evidence that merely extending training will recover the lost performance.

Graph arms trade worse FIT objective for better unseen predictions: AG PPI gains 0.14729 HOLD over AG MLP at 32 epochs despite substantially larger training loss. GenePT PPI gains 0.02313 HOLD over its MLP at 32; heterogeneous adds 0.01596. Thus the graph supplies useful inductive bias within the failed replacement family. The fixed identity target remains harder for graph models, so representation bottlenecks, objective mismatch and incomplete optimization can coexist; these observations do not isolate one causal contribution.

**Saved-model attention measurements**

`unified_graph_attention_audit.py` reads exact saved checkpoint weights and frozen normalized GenePT features, extracts and executes the exact GAT/encoder AST after checking source SHA256, and checks its instrumented forward result against the encoder's actual forward. It performs no training and reads no labels. Six runs cover all three seeds of GenePT PPI and heterogeneous arms at 32 epochs. Detailed results are in `unified_graph_attention_audit_2026-09-25.json`.

On HOLD, heterogeneous mean channel weights are PPI 0.19868, GRN 0.19986, reverse-GRN 0.20288, GO 0.19171 and DepMap 0.20688. Mean inverse-Simpson effective channel count is 4.894 of 5. Channel fusion learned almost uniform weighting, not strong per-node relation specialization.

The two GRN channels mostly operate as self-feature transformations: mean HOLD self attention is 0.92905 for forward GRN and 0.99273 for reverse GRN. Forward GRN has no nonself incoming neighbor for 251/273 HOLD nodes; reverse has none for 271/273. Together these largely self-only branches receive approximately 40% of the mixture. Consequently the heterogeneous gain is confounded with adding self paths and branch capacity; it cannot be attributed solely to useful regulatory edges.

PPI averaging is broad. On HOLD the PPI-only model has mean effective neighbor count 55.96 (including self), median 40.68, and mean self attention 0.06351. The heterogeneous PPI branch has mean 81.76, median 57.49, and self attention 0.02501. This is materially different from the prior successful top-four spectral-neighbor graph. The prior sparsity/locality behavior was not preserved.

There is variance contraction, but not catastrophic constant collapse. Mean HOLD centered stable rank falls 7.57→5.59 from pregraph to final identity in PPI-only and 10.23→7.16 in heterogeneous. Final mean pairwise cosines remain 0.06242 and 0.03827 respectively. Stable rank is an energy concentration statistic, not the literal number of nonzero dimensions. These numbers do not, by themselves, prove oversmoothing caused the performance gap.

The channel score has an algebraically dead direct-self term. Writing its weights as `[a,b]`, the code gives `s_ir = a^T LeakyReLU(W h_i) + b^T LeakyReLU(W m_ir)`. The first term is constant over relations and cancels from softmax. The isolated self-half gradient is numerically 1e-14 while the message-half gradient is 78–124 in a diagnostic weighted-channel sum. Changing only self inputs changes channel weights at float32 rounding scale (maximum~1e-6). **This matches the printed TxPert v1 Appendix A equation**, and is not established as an implementation departure from that equation. Channel weights remain node-dependent through the branch messages. It is a limitation of the printed additive construction and means our description of direct query-conditioned channel attention was too strong. It cannot explain the single-PPI or MLP losses; single-relation channel softmax is necessarily 1.

**Interpretation and limits**

No reproduced NaN, detached-gradient, stale-memory, split-axis or FIT-normalization implementation defect explains the panel. The strongest demonstrated problem is that multiple consequential changes were bundled: response-supervised Family64 was removed, raw feature scaling changed, an unrestricted dense AG encoder was introduced, literal broad PPI replaced sparse spectral neighbors, the graph excluded wider context, and learning was constrained to match a frozen teacher with a fixed two-cosine memory readout. The comparative outcome cannot identify which change caused how much of the gap.

A clean next diagnostic should preserve the existing predictor and geometry while varying one component, or reproduce the paper's actual end-to-end response predictor on the identical split/metric. In either case, do not call this panel a faithful rejection of the paper's best model. For the current heterogeneous graph, a self-loop-only relation control is needed before assigning the gain to GRN/GO/DepMap biology. For raw AG, a structured or otherwise constrained encoder should be compared with equal training/selection conditions, not judged from the 18M-parameter flat MLP alone. These are proposed follow-ups, not runs performed by this audit.
