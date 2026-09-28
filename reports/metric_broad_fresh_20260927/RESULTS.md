# Broad fresh inference panel

Best fresh HOLD:0.5794152321809141, random_broad1 at epoch96. TUNE0.3490983743471531. Original frozen baseline0.5802341478686899 remains the panel winner. Wider FIT function supervision helped the fully randomized model; canonical residual initialization did not close the gap.

| Arm | Best epoch | HOLD | TUNE |
|---|---:|---:|---:|
| canonical_alt_broad05 | 96 | 0.579050425 | 0.347479176 |
| canonical_broad05 | 64 | 0.577428692 | 0.349432943 |
| canonical_broad1 | 96 | 0.577945743 | 0.349280851 |
| canonical_local | 8 | 0.577197156 | 0.348212103 |
| canonical_original | 16 | 0.577021606 | 0.348906848 |
| random_broad05 | 32 | 0.578823775 | 0.347919470 |
| random_broad1 | 96 | 0.579415232 | 0.349098374 |

The alternate canonical student seed reached0.579050425, while the default canonical seed remained below0.578. Broad1 results with the fully randomized student/GNN were0.576800661/0.578066499/0.579399525/0.579012168/0.579415232 at epochs8/16/32/64/96. This is not evidence of a monotonic improving HOLD curve.

A [diagnostic](../metric_aligned_fresh_20260927/query_metric_diagnostic.json) applied the original scorer to saved fresh queries. For random_broad1_e96, that gave HOLD0.579146377 versus the learned metric's0.579415232; query cosine to the original model on HOLD was0.921840. Restoring the old scorer did not recover baseline, motivating stronger query-function supervision and controlled continuation. This diagnostic is not a candidate and changed no training.

Source:7eab817fdae15738062e01bc351fcabb75e721fd. Run36363365740 completed successfully. All43checkpoints, initializations and FIT oracle targets replayed exactly, maximum error0. All232cloud files verified; revision:c60bad8ef307d3eb9d4a2fad7935cb10ef3715ab7a384a87a52fbe20bfbcbde8. Optimizer and RNG states are saved at every evaluated trained checkpoint.

Fresh random and canonical-constructor variants loaded no trained inference weights; teacher and upstream inputs remained fixed. Canonical means identity/zero residual branches and a fresh MLP; its primary seed was the historical initialization seed, not a copied trained checkpoint. No HOLD/TUNE inputs entered optimizer steps. Single models only. Original freeze/pointer unchanged.
