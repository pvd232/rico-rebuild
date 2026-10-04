# Learned fusion closeout: bounded first pass

User-approved starting point: fusion_no_ag canonical TUNE0.359344051/HOLD0.588050241, run36347746162, seed123460. Family64+PPI112 is a fallback, not the primary intervention.

A mandatory array-exact replay gates all experiments. The common biological identity is the saved learned fusion256 plus physicalPPI32. The student's existing FIT ridge/PCA144 plusPPI32 projection stays exact and remains176-D. The teacher consumes that explicit head of the same common identity. Its raw210 FIT bags, ten epochs and all other teacher objectives are unchanged. Similarity consumes the shared288 directly, preserving the fusion's learned neighbor geometry instead of first whitening/recompressing it.

Three frozen-student similarity scales (PPI0,0.5,1) are diagnostic counterfactuals, retaining the reference teacher. TUNE chooses the scale before rebuilding the teacher. Three matched shared-identity student arms then train16 epochs: fixed metric, learned linear metric with cosine-drift anchor0.05, and that learned metric plus FIT-response-neighbor KL0.05. All use the current aligned retrieval T0.2 and biological weight4. The learned metric is initialized at identity; the same metric maps query and donor. FIT self-donors are excluded. Coefficient MSE, correlation and identity losses are logged separately, as are the auxiliary terms and TUNE diagnostics.

This first pass keeps the fusion encoder frozen to isolate its consumers. A subsequent short joint-fine-tuning arm must explicitly send gradients through the fusion and refresh teacher keys from the final common identity; it will not be mislabeled as end-to-end before those operations happen.

Controls, ctrl19/control20, shift, coefficient basis, FIT targets/values and decoder are fixed. No value head. The exact original source contract is retained, including GO/ESM PCA256 and RNA-focused HGNC64/Reactome147. No new AlphaGenome, Joung, source fusion or top20 graph cutoff is added. The12360-column physical interaction support remains available in the frozen PPI32 construction.

Known later global-identifier corrections are an explicit separate qualification before final deployment. This first matched test does not silently mix those corrections into the0.588050 baseline. All source and fitted artifacts are pinned with hashes. Legacy Family64 is used only by the diagnostic baseline teacher; eligible shared-head arms have no old biological Family64 dependency.

## Review before dispatch

- Verified descriptor width176 and common identity288 serve different roles; no student first-layer reset.
- Source -> fusion -> ridge/PCA -> student-feature parity gates detect reconstruction drift.
- Learned metric receives gradients through both query and FIT donor similarity; a nonzero-gradient assertion catches a disconnected head.
- No HOLD response labels enter fitting; TUNE response labels compute diagnostics/ranking only.
- Teacher keys derive from the exact same frozen identity version supplied to student/similarity.
- No PPI/GO input is duplicated through another embedding.
- Every scored head has a saved state/hash and fresh-process prediction replay.
- All numerics run in GitHub Actions on mantra-rico-l4. Local work is source preparation only.
