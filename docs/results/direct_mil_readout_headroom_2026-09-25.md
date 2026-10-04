# Frozen readout headroom audit — 2026-09-25

The donor dictionary and fixed decoder admit substantially better TUNE responses than the learned graph students produce. This localizes a large available improvement to predicting useful mixture weights; it does not prove that the current cosine-logit parameterization or external features can recover the oracle weights on unseen perturbations.

These are TUNE-label-informed diagnostics, not trained deployable models. Zero student fits were added, and no HOLD response arrays were opened. The frozen loader still reads unlabeled HOLD inputs as part of its existing contract.

| TUNE quantity | Mean Pearson Delta |
|---|---:|
| Actual graph students |0.329234–0.329995|
| Uniform donor mixture |0.219647|
| Best found feasible simplex-MSE oracle |0.534579|
| Unrestricted-coefficient MSE oracle |0.595867|
| Generous decoder-plus-shift span Pearson upper bound |0.596749|

The two MSE-oracle Pearson scores are achieved diagnostic values, not Pearson ceilings. Their optimization target is centered gene-space squared error. The final bound projects centered truth into the span of the centered decoder plus each perturbation's shift direction, allowing a larger model class than the current fixed-shift predictor. It is a generous numerical bound on this TUNE set only; it does not establish a HOLD ceiling or whether HOLD 0.62 is attainable.

## Solver and verification

All numerical tensors remained on the L4. The simplex solver used 1,000 fixed batched FISTA iterations, rowwise vectorized simplex projection, donor-coordinate centering and actual-model warm starts. It retained the best feasible solution encountered per perturbation.
Only 3/357 rows met the strict relative optimality-gap tolerance of 1e-6. Median/max relative Frank–Wolfe gaps were 0.000108329/0.000547326. The result is not labeled exactly optimal.

The centered decoder has full numerical rank 210, with singular values 0.73317–4.38271. No modes were discarded in the MSE oracles. The bound uses all thin-SVD left singular vectors; extra numerical directions cannot artificially lower its ceiling.
Centered gene MSE was 0.0019748172 for the simplex solution and 0.0017096512 for unrestricted coefficients.

Fresh-process verification reproduced saved predictions, Pearson values, bounds, optimality gaps and squared errors exactly. Simplex row-sum error was 4.44e-16; objective-reduction identity error was 2.26e-12. This verifies calculations and feasibility, not exact optimality.
Audit runtime: 11.53 seconds. Actions 36176653675 / job 108208784986 succeeded on mantra-rico-l4-regular-2. Source b5d2bb164a601bcf9a9503c7d6a6199f98712a00; independent mathematical/source review and analytic CPU fixtures passed before launch.
All 12 published files (28924760 bytes) verified; Viper revision 2b7b4fd0a8e2eb7d043c680f6164240d5872192532c7d38f1002622fde839c37. Prefix experiments/direct_mil_press_graph/36176653675/.

## Next interpretation

Keep the existing 0.574710 HOLD student as the reference. The new graph mechanism did not earn promotion. Before interpreting another feature ablation, address the nearly constant context, the collapsed trainable response-alignment projection and the noisy-versus-deterministic selection mismatch. The current residual identity path can let supervised prediction bypass context, so this adaptation is not evidence that canonical AdaPert fails. Full AlphaGenome remains a single initializer comparison with real feature vectors after that mechanism is made informative, rather than a new broad modality sweep.
