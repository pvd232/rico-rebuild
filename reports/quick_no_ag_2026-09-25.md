# Quick no-AlphaGenome replay — 25 September 2026

Completed exploratory run 36212594613, source f37eaea1ae05df3bb9be2e498057e00edc39d998. Verification, independent review, detailed gradient tracing and replay were explicitly waived by the user. No production promotion.

Six fresh fits, seed 123460, fixed reporting at eight full-FIT updates. Teacher, graph, controls, memory, decoder, shift and original coefficient-space loss remain fixed. Shared same-shape non-adapter parameters start identically.

| Placement | Features | FIT gene PD | TUNE gene PD | HOLD gene PD | Parameters | Seconds |
|---|---|---:|---:|---:|---:|---:|
| late | ag | 0.281271232 | 0.231379775 | 0.364928328 | 5118740 | 6.6 |
| late | no_node_features | 0.244821753 | 0.224813671 | 0.364449737 | 5118740 | 6.3 |
| late | raw_priors | 0.388250426 | 0.313513469 | 0.525527334 | 976980 | 5.9 |
| late | genept | 0.328655961 | 0.289044122 | 0.466518534 | 714868 | 5.8 |
| early | raw_priors | 0.389183208 | 0.315252955 | 0.526705121 | 976980 | 148.4 |
| early | genept | 0.328207103 | 0.288603171 | 0.463042213 | 714868 | 148.8 |

Raw priors are gene-family, PPI, GRN and CORUM. No direct AlphaGenome feature is supplied to either replacement encoder. Predicted FIT Control64 remains in-sample; this upstream caveat is unchanged.

Early AG uses the archived baseline from 36197261375 at update 8: TUNE 0.232530224065074, HOLD 0.3690771472180642. The late AG baseline was freshly retrained. Raw-prior replacement improves early HOLD by +0.157627974 and late HOLD by +0.160599006.

This implicates the AG initializer as a poor choice for this short-training setup, not overfitting as an isolated cause. Replacement also changes capacity from 5.119M to 0.977M parameters; both FIT and TUNE improve. Blanking features without a replacement does not help the late model. The two raw-prior placements differ by only +0.001178 HOLD in favor of early, with no uncertainty estimate. No convergence, seed robustness or globally optimal architecture claim is made. The roughly 0.575 historical reference remains higher and is not an equal-budget comparator.

The adjacent JSON directory retains original observations and policy. Full weights, normalizers and predictions remain in the corresponding quick_no_ag directory on the L4; no verified Viper model was published.
