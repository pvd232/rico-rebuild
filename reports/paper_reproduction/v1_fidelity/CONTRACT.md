# Attached AdaPert v1 fidelity reconstruction

Source of this directive: the user's attached `AdaPert.pdf`, arXiv:2602.18885v1, 19 pages, February 2026, SHA256 `a7b79ed73367493faa124ca967e1caced6a86ac3dce5036893043e74034198bd`. Earlier run 36228538641 remains an immutable, unsuccessful v2-based reconstruction. Its reported native batch-matched test PD 0.387463 does not establish that AdaPert's published method fails.

## Recovered facts and executable corrections

| Boundary | Attached PDF | Earlier implementation | New explicit implementation |
|---|---|---|---|
| Semantic source | Appendix A.3 / Table 7: GenePT from NCBI/UniProt, Ada 1536 coordinates, 93,800 entries, 4,790 of 5,000 HVGs | Zenodo 10030426: actual dictionary has 33,985 entries | Zenodo 10833191 v2 Ada archive: actual dictionary has 93,800 entries; exact name matching recovers 4,790/5,000 native HVGs, matching Table 7; missing perturbations remain explicitly recorded |
| DEG membership | Eq.14: p<0.05 | FDR<0.05 plus absolute approximate log2FC>0.25 from later-version description | Unadjusted p<0.05; no extra filtering |
| Reconstruction | Eq.15: E[||pred−truth||²]; prose also calls it mean squared error | Average across genes and cells, alongside gene-summed non-DEG term | Literal equation: sum genes, average cells; record per-gene MSE separately |
| Non-DEG loss | Eq.16: sum gene-wise Huber, average samples | Gene sum | Preserve gene sum and lambda_non=0.01; no silent rebalance |
| Alignment | Eq.20: squared distance of normalized vectors | 2(1−cos), unequal at zero vectors under common numerical conventions | Compute normalized-vector squared distance directly; disclose zero normalization extension |
| Structural encoding | Eq.6: linear mean-neighbor propagation | Four GATv2 skip-cat layers based on later v2 appendix | Primary `equation6_mean` is literal Eq.6; a separately named `v2_gat_control` changes only this source interpretation |
| Decoder conditioning | Eq.3 and Figure 2: basal and perturbation/context state | Basal + context + semantic bypass from v2 appendix | Basal + context only; semantics condition sparse selection |
| Selector | Eqs.11–13: categorical Gumbel-softmax, threshold and binary sum | Same forward, log-probability sigmoid surrogate | Preserve hard forward; use categorical-probability straight-through surrogate explicitly, not an author-code claim |
| Evaluation | Eq.22: both changes relative to Xc; text names cell-eval | Selected batch-matched native PD | New run selects common-observed-global-control PD; report batch-matched PD as secondary. This is a NEW selection contract, not relabeling old results |

The recovered v2 Ada dictionary matches both stated entry count (93,800) and native HVG coverage (4,790/5,000). Exact case-sensitive symbols are necessary: case-folding this archive creates 368 conflicting entries and must not silently substitute vectors. These matching statistics identify a much better-grounded public asset; they still do not prove the authors used identical archive bytes.

The reduction is an explicit choice where notation and prose can admit different conventions. Changing from a gene mean to a gene sum changes reconstruction's relative weight against unchanged auxiliary terms by 5,000; it is not evidence that the authors' executable code necessarily uses the sum. The old and new scores must retain their metric/control labels.

## Unrecovered details remain unrecovered

No official AdaPert implementation/checkpoint was established by the inspected public sources. An author-associated `qkrdmsghk/PertVCFM` repository (commit `0b5625a84b0c99cb9df958ecd4e009870dc52df1`) was inspected; it is not presented as AdaPert code. The exact author-selected graph operator, depth/width, dropout, decoder/projection details, loss reductions, lambda_align, Gumbel temperature/threshold/backward estimator, inference sampling policy and optimizer recipe have not all been established.

The primary model uses four literal mean layers, latent width 64, basal/decoder width 512, dropout 0.2, lambda_non=0.01, lambda_align=0.1, temperature 1, threshold 1/N and categorical straight-through gradients. These are recorded reconstruction choices. Empty subgraphs have no top-one replacement or cardinality rescaling; zero vectors normalize to zero and are counted. This numerical convention is not defined in the paper. The same trainable signed-response projection is used in both source interpretations.

The graph control substitutes the later-version four-layer GATv2 skip-cat operator while preserving the new data, semantics, decoder, losses, sampler and training. It is a bounded check of contradictory/insufficient source descriptions, not another fusion architecture or an exact v1 equation-6 reproduction.

## Data and evaluation contract

Use the published TxPert K562 data and original perturbation-level split, whose cell/split counts agree with attached Table 4: train 111,770 cells (733 treated genes plus shared controls), validation 10,918 cells / 82 perturbations, test 38,475 / 272; 5,000 expression outputs. Matching counts does not prove identical AdaPert author bytes. Keep native preprocessing unchanged, no RICO data substitution. Native STRING top-20 graph must have 4,509 nodes / 89,793 directed input edges, matching Table 6. The equation-6 neighbor operator deduplicates source/destination pairs and adds no unmentioned self-loops.

Welch testing versus pooled individual training controls is declared, because the statistical test is unspecified in Eq.14. Only FIT cells supply DEGs and Huber calibration. Huber delta is the empirical standard deviation of FIT non-DEG cell effects, with proportionality constant 1; the paper leaves that constant open. The caller does not consume validation/test responses for either quantity. Cached builder identity and public input hashes bind a new `adapert_v1_native_data.pt`, never the earlier v2 cache.

Source inspection of official cell-eval `6928cf8bd7a706040ccfd13119e4085726dee64a` found `metrics/_anndata.py::pearson_delta` using per-perturbation mean differences and SciPy Pearson correlation; `BulkArrays.perturbation_effect` subtracts each side's supplied controls. Our primary metric corresponds to providing identical observed global controls on both sides. The exact author cell-eval revision and evaluation-input control convention were not supplied, so package/author equality is not asserted. All 272 test rows remain, no DEG-only or convenient subsetting.

## Training and stopping

Only AdaPert candidates run on the user's requested `mantra-rico-l4`; no concurrent training, TxPert retraining or fusion. The existing RICO environment remains unchanged. Use the already isolated Python 3.12 / Torch 2.6 CUDA 12.4 paper environment and pinned author GAT code.

Each source interpretation gets up to 100 full cell epochs, AdamW lr=5e-4, weight decay=1e-4, batch=64/drop-last, ReduceLROnPlateau factor=.5, scheduler patience=5, early stopping after 20 epochs without at least 1e-5 validation improvement. There is NO 110-minute scientific cutoff. Table 8 lists 100/200 epochs, 20/30 early-stop patience and schedulers **for the TxPert baseline search**: these are useful declared choices, not a recovered AdaPert training recipe. A workflow infrastructure timeout, if reached, is an interruption to resume, not model convergence or a negative result.

Epoch checkpoints include model, optimizer, scheduler and Python/NumPy/Torch/CUDA RNG states, prior history and best-checkpoint bookkeeping. Resume rejects changed source/config/input identities. Maximum validation global-control PD selects each checkpoint; test is scored afterward. Both control conventions are reported. No native score satisfies the separate 0.620 RICO target. No production model is promoted. Numerical reproduction remains unestablished until output, protocol and remaining fidelity gaps support it.

## Focused evidence

Tests exercise Eq.6 against explicit one-hot propagation, exact binary threshold forward, the declared categorical surrogate derivative, shift invariance, deterministic fixed-noise behavior, no hidden empty-set fallback, Eq.20's zero-vector distinction, p-only DEG membership, reconstruction/Huber reductions, decoder conditioning and reload determinism. This is author self-checking, not a claimed independent code review. No extensive full-graph gradient audit is a launch prerequisite.
