# Does training through the residual improve Family64?

The reference is the original Family64 checkpoint with the 0.75 correction added at inference. Its three-seed mean is 0.667048 on TUNE and 0.629724 on HOLD. Earlier comparisons on these splits motivated this exploratory test.

## Paired design

Keep the original RICO control bank, whitened OT at ε = 1, 64 control states, Family64, STRING112, the 128-column decoder basis and the original TUNE stopping rule. Use all three seeds 123464, 123465 and 123466. Each seed starts from its saved 25-epoch cell teacher. Keep the original subsequent teacher updates. The two arms share a seed, inputs and predictor initialization.

| Arm | Gene loss | TUNE and inference |
|---|---|---|
| Selection | Original prediction | Corrected prediction |
| Joint | Corrected prediction | Corrected prediction |

For both arms, use the same retrieval probabilities and add 0.75 times the weighted measured FIT responses projected outside the fixed basis. Withhold the current query and every masked donor from this correction in training. Keep α fixed throughout. No ensemble enters this experiment.

## Decision

For each arm and seed, choose the earliest checkpoint with the highest TUNE mean Pearson Δ. Rank arms by the arithmetic mean of those three TUNE scores. Retain the inference reference if neither beats its TUNE score. Ties favor the inference reference, then selection. Freeze the decisions, paths and hashes before scoring HOLD. Verify each model reproduces its selected TUNE prediction before reading HOLD targets.

The primary contrast is joint minus selection. Secondary contrasts compare each arm with the existing inference reference. Report all seeds, perturbation-level paired differences and 95% intervals from 10,000 bootstrap resamples of perturbations after averaging seed differences. The intervals condition on the models and split. Training and scoring use the direct experimental runner outside VIPER.
