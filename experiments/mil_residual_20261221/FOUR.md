# Control supervision versus response supervision

## Fixed comparison

Report separate three-seed means for each combination of Hopfield or MIL and Response64 or Control64. Each fit produces its own predictions. Use the same 1,703 FIT donors, 82 TUNE queries, 272 HOLD queries and 5,000-gene global-control Pearson Δ target. Use the RICO control bank with whitening, 64 states and ε = 1. Keep the response basis and retrieval values fixed.

Response64 uses the historical FIT response coordinates. Control64 fits the annotation ridge to 64-dimensional FIT control-state distributions for the same perturbations. Keep all 6,766 columns, standardization fitted on FIT, and ridge 100,000. Refit the separate control predictor's input against the same control targets where applicable. Replace teacher identity, student identity and proxy similarity together. Retrain the cell teacher from initialization. Retain response supervision in the response model, including observed FIT graph values and donor keys. Control-only describes supervision of the identity. Control-state assignments are estimated from the experiment, so this comparison cannot establish causality or identify pre-treatment states.

## Follow-up and stopping rule

The joint MIL correction changed little relative to the inference correction. Test whether donor concentration limits recovery. On the three locked joint checkpoints compare inference temperature multipliers 0.975 (current), 0.90 and 1.05. Use the same temperature for the original decoder and residual, with α fixed at 0.75. Select once on mean Response64 TUNE across seeds, first entry wins ties. Freeze the multiplier across MIL identities and show the original setting as a sensitivity check. Keep training and epoch selection at the original temperature. Use the existing calibrated Hopfield recipe, recalibrating loss weights once per representation, and select its checkpoint and retrieval policy on TUNE per seed.

End the exploratory search after this test and the paired identity comparison. Score HOLD only after the respective TUNE decisions. Report paired intervals over perturbations, with seeds averaged within each perturbation. All comparisons are exploratory direct runs outside VIPER.

## Additional review requested after the temperature decision

The existing multiplier won on Response64 TUNE at 0.667055, ahead of 0.90 at 0.666957 and 1.05 at 0.666288. The additional review opens one final exploratory test of donor weighting, separate from the fixed four-model table. No new checkpoints or ensembles enter this test.

- MIL keeps the decoder intact. For the residual alone, compare the original weights with weights multiplied by the square root or first power of FIT reliability (floor 0.05), or weights raised to 0.75 or 1.25. Normalize rows and preserve masks. Use one change at a time.
- Hopfield keeps the selected policy and donor membership. Divide donor weights by the centered gene-profile RMS raised to power 0, 0.5 or 1 and normalize. This checks whether large response norms dominate the weighted mean.
- For each architecture, select once by three-seed Response64 mean TUNE, preferring the original on ties. Freeze the rule for both identities. Report every TUNE candidate and the paired HOLD contrast for the selected rule. Stop after these two tests.
