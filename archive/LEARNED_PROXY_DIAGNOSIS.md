# Frozen-checkpoint diagnosis of the Family64 replacement

2026-10-04. Diagnostic code: [diagnose_learned_proxy.py](tools/diagnose_learned_proxy.py). Models and their selected epochs are unchanged. This analysis reads FIT training data and TUNE truth; it does not read HOLD truth, retrain either network, or choose another checkpoint. No Viper publication occurs.

## Findings

The evidence separates two issues. The new learned proxy kernel has weaker TUNE predictive utility than the fixed annotation kernel. Separately, both biological graph representations have substantially weaker response information accessible to a common linear readout than the actual CORUM-removed baseline Family64. Neither graph exhibits wholesale collapse.

### Biological and response graph states remain active

For the learned arm, centered covariance entropy effective rank is 65.28 for the 176D biological graph, up from 45.42 at initialization. Its largest centered component explains 5.96% of variation; mean distinct-gene cosine is 0.0293, with no nearly constant columns. Effective rank rises through the three trained layers: 54.28, 60.23, 65.28. This is inconsistent with all genes converging to one common state. It does not prove every biological distinction is preserved or useful.

The 64D response graph has effective rank 22.07. Zeroing its final response-to-student projection at inference lowers TUNE from 0.634494 to 0.615918. In the fixed arm it lowers TUNE from 0.639467 to 0.608075. The branch affects predictions and helps the frozen model. These inference interventions change its input distribution; they are sensitivity tests, not estimates of what retraining without that branch would achieve.

The learned similarity head is more concentrated than G: effective rank 18.67/64, with its largest component accounting for 23.53% of centered variation. It remains nonconstant. Low effective rank alone does not establish degeneration.

### Learned proxy similarity does not generalize well under the task metric

Each kernel produces a weighted mean of exactly the same FIT response64 values. We decode the query-root proxy through the common frozen response projection and gene basis, add the common predicted control shift, and score TUNE Pearson delta. The response-coordinate round trip is checked against saved graph_values. These are proxy-only diagnostic scores, not full student scores.

| Kernel | Mean effective TUNE donors | TUNE proxy-only PD | FIT leave-one-out response64 MSE |
|---|---:|---:|---:|
| Fixed annotation cosine, top16 | 11.93 | 0.632536 | 0.858720 |
| Historical complete Family64 cosine, top16 | 12.94 | 0.622326 | 0.737534 |
| Learned graph cosine, dense | 420.90 | 0.591198 | 0.784318 |
| Same learned cosine, restricted to top16 | 14.84 | 0.591132 | 0.702427 |

Effective donor count is 1/sum_j(w_j squared), averaged over TUNE genes. Only 20.01% of the dense learned attention mass lies in its top16 donors. TUNE proxy RMS is 0.3362 for learned dense, 0.6039 for annotation, and 0.8015 for Family64. Dense attention strongly averages responses. However, sparsifying the frozen learned kernel restores amplitude (RMS 0.6346) and improves FIT reconstruction without improving TUNE PD. Dilution alone is therefore insufficient to explain the poor proxy-only result.

Replacing the learned kernel with fixed annotation proxies inside the frozen learned model improves full TUNE from 0.634494 to 0.637972. That directly supports a harmful contribution from the learned proxy path at this checkpoint, subject to the inference-distribution caveat.

FIT leave-one-out MSE is a training diagnostic: both Family64 and the learned graph were fitted using FIT response labels. It is not cross-fitted generalization accuracy. Improved FIT MSE alongside worse TUNE PD supports a generalization and/or objective-alignment problem; these different metrics do not establish classical overfitting by themselves.

The fixed annotation root proxies outperform Family64 root proxies on TUNE in this diagnostic. This weakens the earlier idea that Family64's main special advantage was universally better proxy neighbors. Root-only decoding does not measure every proxy used elsewhere in the response graph.

### Family64 is more directly response-predictive

A common linear probe uses FIT-standardized frozen features to predict graph_values. Ridge penalty is 0.01 per FIT observation for every representation, with no feature-specific tuning. Predictions use the same response64-to-expression readout and control shift as the proxy diagnostic. TUNE is evaluation only.

| Frozen features | FIT response64 MSE | TUNE linear-probe PD |
|---|---:|---:|
| Actual baseline direct Family64, CORUM contribution removed | 0.321849 | 0.608413 |
| Fixed-arm biological graph176 | 0.754902 | 0.544261 |
| Learned-arm biological graph176 | 0.737843 | 0.546576 |

The baseline dependency is read directly; its complete Family64 is checked exactly against the corresponding saved experiment dependency. Baseline dependency SHA256: 50137204befaf24bb06c4c6ec054c19d29af83db1ff53e3096067784d81dc2d2. This avoids conflating the baseline's direct CORUM-removed descriptor with the complete Family64 used for historical proxies.

The direct Family64 effective rank is 51.34/64. G has higher effective rank and more coordinates, yet lower performance under this common readout. Dimensions and noncollapse do not imply equally useful response representations. One regularized linear probe cannot prove information is absent from every possible nonlinear decoder or settle optimal regularization.

## What Family64 supplied

Family64 was a strongly regularized affine regression from preprocessed biological priors to centered, whitened FIT response-SVD64 targets, followed by FIT-standardization of its predictions. Its coordinates were already supervised predictions of response programs before student training began. The regression solution was computed directly using the full FIT set.

The graph state G is learned through the coupled student objective. The new auxiliary task predicts a response by choosing convex weights over other genes' responses. That gives G useful gradients but does not impose the same direct prior-to-response-coordinate regression task. A network's ability to represent a map does not imply that this different objective, architecture, input processing, and optimization will recover it.

The strongest present lead for the original baseline gap is weaker directly response-predictive biological features, with the newly learned proxy kernel adding another small degradation. This is a supported hypothesis, not a complete causal allocation of the approximately 0.0246 HOLD gap. Direct Interaction112 removal, annotation processing/CORUM differences, and the retained teacher objective remain additional differences.

## Receipts

- [Learned checkpoint diagnostics](archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/learned_proxy_learned_20261004_s123464/representation_diagnostics.json)
- [Fixed checkpoint diagnostics](archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/learned_proxy_fixed_20261004_s123464/representation_diagnostics.json)
- [Original experiment methods](LEARNED_PROXY_METHODS.md)
- [Selected full-model results](LEARNED_PROXY_RESULTS.md)

Each diagnostic pass took about 16 seconds after Python startup/data access. Both selected models were inspected on their respective L4s. No trained checkpoint was modified.
