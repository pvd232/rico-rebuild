# Direct-MIL FIT-neighbor support diagnostic — 2026-09-25

The existing graph gain is small and does not establish generalization beyond close FIT neighbors. On HOLD, GenePT's incremental gain is concentrated among genes with less direct access to observed FIT response anchors. This pattern is exploratory and weaker on TUNE. Coarse neighborhood-support mixture differences do not explain the TUNE/HOLD ranking reversal after reducing the identity loss.

This diagnostic ran without training on `mantra-rico-l4-regular-2`, using the saved predictions from run `36155519741`. It exactly reproduced all fifteen models' TUNE/HOLD scores (differences only at floating-point aggregation precision). Three student seeds share a fixed teacher, graph construction, data split, features and decoder. No response-derived feature transform was fitted for this diagnostic.

## Overall scores

All entries average the three matched student seeds.

| Configuration | TUNE Pearson Delta | HOLD Pearson Delta |
|---|---:|---:|
| Original baseline | 0.347694 | 0.572061 |
| Graph, identity weight 1 | 0.348191 | 0.572472 |
| Graph + GenePT, identity weight 1 | 0.348144 | 0.573130 |
| Graph, identity weight 0.1 | 0.348807 | 0.570857 |
| Graph, identity weight 0 | 0.346246 | 0.569614 |

## Support definitions

Each support measure has one threshold, fixed from the FIT median before opening TUNE/HOLD response arrays. The weak bin includes values at or below that median; the strong bin includes values above it. FIT self-neighbors are removed. The identical threshold applies to both evaluation splits.

| Support measure | Construction | FIT median threshold | TUNE weak / strong | HOLD weak / strong |
|---|---|---:|---:|---:|
| Family64 KNN16 similarity | Mean cosine to the closest sixteen FIT Family64 vectors, using FIT centering/scaling | 0.655207 | 171 / 186 | 109 / 164 |
| PPI112 KNN4 similarity | Mean cosine to the closest four FIT vectors in the student's PPI112 block | 0.771100 | 188 / 169 | 128 / 145 |
| Direct PPI FIT-anchor mass | Total normalized edge weight assigned to observed FIT anchors among the graph root's four actual PPI neighbors | 0.749918 | 183 / 174 | 150 / 123 |

The Family64 vectors remain the existing supervised, all-FIT descriptors. Removing a FIT query from the similarity search does not remove its earlier response influence in Family64. Consequently this is a support analysis of the current system, not a fully cross-fitted representation. PPI112 similarity and actual graph FIT-anchor mass measure different forms of support.

Here, "PPI neighbors" refers to the existing graph's top-four cosine neighbors in corrected PPI spectral features. These are the actual edges used by that saved model, not literal physical PPI-union edges. The new unified encoder panel separately uses the physical PPI-union topology.

## Family64 support: harder genes remain much harder

| Split / support | Genes | Baseline Pearson Delta | Graph gain over baseline | Graph + GenePT gain over baseline | GenePT gain over graph |
|---|---:|---:|---:|---:|---:|
| TUNE weak | 171 | 0.256329 | +0.000141 | −0.000640 | −0.000782 |
| TUNE strong | 186 | 0.431692 | +0.000824 | +0.001451 | +0.000627 |
| HOLD weak | 109 | 0.395525 | +0.000294 | +0.001661 | +0.001367 |
| HOLD strong | 164 | 0.689393 | +0.000488 | +0.000675 | +0.000186 |

The weaker-support HOLD group receives a larger mean text gain, but the corresponding TUNE group loses. All Family64-bin crossed-bootstrap 95% intervals for these gains include zero. On HOLD, Spearman correlation of Family64 support with the text increment over graph is −0.177; on TUNE it is −0.031. These small effects do not demonstrate extrapolation beyond close neighbors.

## Actual graph anchors: text may compensate for sparse response anchors

| Split / direct FIT-anchor mass | Genes | Graph gain over baseline | Graph + GenePT gain over baseline | GenePT gain over graph |
|---|---:|---:|---:|---:|
| TUNE weak | 183 | +0.000141 | +0.000273 | +0.000132 |
| TUNE strong | 174 | +0.000871 | +0.000636 | −0.000236 |
| HOLD weak | 150 | −0.000241 | +0.001301 | +0.001543 |
| HOLD strong | 123 | +0.001206 | +0.000785 | −0.000421 |

This directional pattern appears on both splits: graph alone gains more with stronger observed FIT-anchor support, while the text increment is more favorable with weaker support. The HOLD weak-anchor text increment has descriptive crossed-bootstrap 95% interval `[+0.000150, +0.003367]`; the TUNE counterpart's interval is `[−0.000758, +0.000936]`. The HOLD result is one subgroup among multiple exploratory comparisons and is not independent confirmation or a promotion criterion.

A concrete architectural hypothesis is that a shared graph encoder can use biological and semantic node features when observed response anchors are insufficient. These data favor checking that mechanism explicitly; they do not establish that appending another descriptor will close the gap to 0.62.

## Support composition does not explain identity-loss ranking reversal

Reducing identity weight from 1 to 0.1 improves overall TUNE by `+0.000616` but reduces HOLD by `−0.001615` relative to graph with weight 1. HOLD worsens in both weak and strong groups under all three support definitions.

To inspect a simple composition explanation, both splits were reweighted to the same pooled weak/strong mixture for each support measure. This is a descriptive marginal adjustment, not a causal analysis.

| Common mixture based on | Adjusted TUNE effect of weight 0.1 vs 1 | Adjusted HOLD effect of weight 0.1 vs 1 |
|---|---:|---:|
| Family64 support | +0.000539 | −0.001728 |
| PPI112 support | +0.000585 | −0.001713 |
| Direct PPI FIT-anchor mass | +0.000620 | −0.001597 |

The sign reversal persists. Support proportions alone, at this resolution, do not account for it. The result does not diagnose leakage or an evaluator bug.

## Artifacts and limits

- `direct_mil_support_diagnostic.py`: exact executed standalone diagnostic source.
- `direct_mil_support_diagnostic_2026-09-25.json`: full scores, support distributions, all subgroup contrasts, descriptive intervals, per-gain rank correlations and input hashes.
- `per_gene_support_and_scores.npz`: named perturbation rows, support measurements and all per-seed row scores; stored with the remote diagnostic artifacts.
- Remote output: `/home/machina/rico-controlstate-stopping-experiment/support_diagnostic/20260925`.

The crossed bootstrap resamples three student seeds and perturbation rows (2,000 replicates). It ignores model-selection uncertainty, shared upstream estimation, repeated HOLD reuse and the multiplicity of these exploratory subgroup comparisons. No model was selected or production freeze changed by this diagnostic.
