# Frozen-checkpoint donor study

The requested extension starts from [the four frozen models](FOUR.md) at `adeeb7e2`. All runs reuse their original checkpoints. The previous results motivated this exploratory comparison. Keep the selected reliability correction for MIL and amplitude correction for Hopfield. Do not combine competing new rules. Select one rule per architecture by mean Response64 TUNE across its three seeds. Favor the existing rule on ties. Freeze both choices before HOLD and apply the same choice to the corresponding Control64 model. Report both identities, fixed and selected, using paired intervals. Report scores of individual predictors averaged across seeds.

## Candidate rules

- **Agreement, MIL.** The decoder predicts B with fixed basis Q and the weighted donors provide the missing directions. Tilt residual weights by exp(β cosine(BQ, YQ)), where Y contains measured FIT profiles and β is 1 or 2. A good donor should be consistent with the decoder on the subspace both can describe.
- **Scale, MIL.** Let C be the donor average in the basis and let g be the projection coefficient of BQ onto C, clipped to [0.5, 2]. Multiply the original residual contribution by g or its square root. This tests whether a single global scale systematically overcorrects weak queries.
- **Donor frequency, Hopfield.** Compare donor frequency in the FIT teacher to retrieval by the fitted encoder on FIT, excluding the diagonal in both. Add 0.1 divided by the FIT count to each frequency. Tilt the final weights by the ratio clipped to [0.25, 4] or its square root. This allows common biological responses to remain common while penalizing excess retrieval.
- **Shrinkage, both.** For the bank under consideration, interpolate from the FIT mean to the donor-weighted mean. Reduce the query-specific contribution in proportion to the weighted local scatter divided by its squared distance from the FIT mean. Use multipliers 0.5 and 1, and clip the retained fraction to [0, 1]. This is a variance proxy. MIL applies it only to the residual. Hopfield applies it to the entire retrieved response.

Validate unchanged score vectors, donor masks and normalization. Keep response training, cell data and all TUNE decisions outside the prediction functions. End the round once both selected rules and their controls have been scored.
