# Frozen-checkpoint donor study

The requested extension starts from [the four frozen models](FOUR.md) at `adeeb7e2`. All runs reuse their original checkpoints. The previous results motivated this exploratory comparison. Keep the selected reliability correction for MIL and amplitude correction for Hopfield. Do not combine competing new rules. Select one rule per architecture by mean Response64 TUNE across its three seeds. Favor the existing rule on ties. Freeze both choices before HOLD and apply the same choice to the corresponding Control64 model. Report both identities, fixed and selected, using paired intervals. Report scores of individual predictors averaged across seeds.

## Candidate rules

- **Agreement, MIL.** The decoder predicts B with fixed basis Q and the weighted donors provide the missing directions. Tilt residual weights by exp(β cosine(BQ, YQ)), where Y contains measured FIT profiles and β is 1 or 2. A good donor should be consistent with the decoder on the subspace both can describe.
- **Scale, MIL.** Let C be the donor average in the basis and let g be the projection coefficient of BQ onto C, clipped to [0.5, 2]. Multiply the original residual contribution by g or its square root. This tests whether a single global scale systematically overcorrects weak queries.
- **Donor frequency, Hopfield.** Compare donor frequency in the FIT teacher to retrieval by the fitted encoder on FIT, excluding the diagonal in both. Add 0.1 divided by the FIT count to each frequency. Tilt the final weights by the ratio clipped to [0.25, 4] or its square root. This allows common biological responses to remain common while penalizing excess retrieval.
- **Shrinkage, both.** For the bank under consideration, interpolate from the FIT mean to the donor-weighted mean. Reduce the query-specific contribution in proportion to the weighted local scatter divided by its squared distance from the FIT mean. Use multipliers 0.5 and 1, and clip the retained fraction to [0, 1]. This is a variance proxy. MIL applies it only to the residual. Hopfield applies it to the entire retrieved response.

Validate unchanged score vectors, donor masks and normalization. Keep response training, cell data and all TUNE decisions outside the prediction functions. End the round once both selected rules and their controls have been scored.

## Results

| Single-model mean | Frozen TUNE | Selected TUNE | Frozen HOLD | Selected HOLD |
|---|---:|---:|---:|---:|
| MIL Response64 | 0.667253 | 0.667253 | 0.629966 | 0.629966 |
| MIL Control64 | 0.663507 | 0.663507 | 0.626572 | 0.626572 |
| Hopfield Response64 | 0.653295 | 0.654090 | 0.605000 | 0.603860 |
| Hopfield Control64 | 0.641751 | 0.641771 | 0.604144 | 0.604592 |

**MIL retained the original reliability rule.** None of the six new settings improved the primary TUNE mean. The nearest alternative, an agreement tilt of 1, was lower by 0.00000093. Neither scale adjustment nor shrinkage helped. Only the selected rule was scored on HOLD.

**Hopfield selected full donor-frequency adjustment.** On Response64, average total variation between the encoder and teacher FIT donor marginals fell from 0.12154 to 0.02510 before amplitude adjustment. The correction improved TUNE by 0.000795 but reduced HOLD by 0.001140 across all three seeds. The paired 95% interval was [−0.001902, −0.000414], with 122 of 272 perturbations improving. Matching aggregate donor use more closely can still worsen predictions for individual queries.

The same correction on Control64 increased HOLD by 0.000448, with a paired interval of [−0.000245, +0.001161] and 153 wins. The change varied in sign across seeds. Control64 favored shrinkage on its own TUNE scores, but the common rule was chosen with Response64. The previously frozen table and this follow-up are distinct experiments.

### Reproduction

In the [prepared experiment directory](FOUR.md), run `python -m arm.followup "$D" "$arch" tune` for both `hop` and `mil`. Once both decisions exist, repeat with `hold`. Each pass validates the predecessor against its score arrays. The second execution used the committed import order and reproduced all 94 arrays across the four files exactly, including the four perturbation axes. No weights were refitted. These are exploratory inference results outside VIPER.

The [summary](followup.json) records every candidate TUNE mean, per-seed HOLD scores, model-selection hashes, FIT donor diagnostics and digests of the full score files. Paired intervals resample perturbations 10,000 times after averaging seed differences, using NumPy seed 20261221 and the benchmark row order. The intervals condition on this split and these models.
