# Attention-head and teacher-conditioning panel — September 26, 2026

Reference: aligned_legacy@16, seed 123460, TUNE 0.34798872555138527, HOLD 0.574751385138619.
Base data/source lineage: 95187fabb09db342ab848f5c9c77c2a9c8eb4f2a.
Run on mantra-rico-l4; no local training.

Eight fixed arms, one seed, no Cartesian-product sweep:
- Family64 with 1, 2, 4, or 8 attention heads.
- Four heads with predicted Control64, PPI112, learned KNN-PPI-GNN + GenePT64, or no identity contribution.

Every arm retains the exact SVD64 response-cell inputs and selected FIT cells, input64->256->128 cell encoder, identity-D->256->128 encoder, additive fusion, attention residual/LayerNorm, MIL pooling and coefficient head. Head ablation reuses exactly identical projection tensors and every other initial parameter; total width remains 128. PPI112 changes only the first identity projection's input width; all common weights/biases match. The no-identity arm zeros the complete identity output, including bias, while retaining inactive parameters for count comparability.

Control64 is cluster_probability_fit/tune/hold, not observed cell-cluster labels or response64. PPI112 is the exact interaction tail of the frozen 176D descriptor. Graph64 is captured immediately before the saved GraphStudent concatenates it into its 240D input. Its model SHA256 is 83ff7d313f91ab03a0449ac84c564089006cc291520dc4b5f7718205f01e3049, from run 36151406822. That arm was selected on TUNE in its original panel. Its original saved coefficient predictions must replay within 1e-6. Root FIT responses are excluded from every local graph seed; only other FIT observed responses are anchors. Family64 and graph components remain FIT-trained, not fully cross-fitted.

Control64 and graph64 are scaled using FIT per-coordinate means/std to match the Family64 conditioning scale. PPI112 and Family64 retain exact baseline scaling. Descriptors are frozen while training the teacher.

Teachers retain the original 40-epoch objective, AdamW configuration, batch sequence and FIT leave-one-out checkpoint selection at epochs 1/5/10/...40. The four-head baseline is retrained, and its keys must match the saved baseline within 1e-6. Students are retrained for a fixed 16 epochs with identical initial weights/batch order, frozen 176D inputs, aligned objective, raw coefficient memory and scorer. Final Family64 auxiliary retrieval cosine, control shift and gene decoder remain unchanged. This isolates teacher conditioning; it does not test replacing the student descriptors or removing Family64 from the whole model.

TUNE ranks all arms and the two subpanels. That selection is written before opening HOLD labels. All completed arms report HOLD. No production promotion. Perturbation bootstrap intervals condition on the single seed.

Code review before launch:
- Verified intended artifact semantics and explicit split/perturbation-axis assertions.
- Frozen source hashes and graph checkpoint hash are checked.
- Exact graph state extracted through a forward pre-hook; no reimplementation of graph propagation.
- Head-count changes preserve tensors and parameter count.
- Common initial weights checked against the original teacher; fresh baseline is an execution parity gate.
- Teacher objectives and student objective/scorer reuse the previously verified implementation.
- Teacher/student checkpoint reloads verify keys/predictions.
- Attention entropy/head similarity are diagnostics on 16 fixed FIT bags only; not selection criteria.
- Another authorized workload may share the L4. No processes are stopped; timing is descriptive.
