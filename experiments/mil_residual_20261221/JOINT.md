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

## Result

| Three-seed mean Pearson Δ | TUNE | HOLD |
|---|---:|---:|
| Inference reference | 0.667048 | 0.629724 |
| Selection | 0.667048 | 0.629724 |
| Joint | 0.667055 | 0.629752 |

Joint won the stated TUNE rule. Its HOLD gain over selection was 0.000028 across 272 genes, with a paired 95% bootstrap interval of [−0.000033, +0.000097]. It improved 135 of 272 perturbations on the seed mean and two of three seed means. The evidence supports a negligible difference between these training strategies. Use joint for subsequent paired identity comparisons under the locked rule.

The [decision record](paired_lock.json) precedes HOLD scoring. The [score archive](archives/paired_scores.zip) contains training receipts, the lock and both score arrays. Run `python experiments/mil_residual_20261221/paired.py` to reproduce the [summary](paired_summary.json) and the [TUNE](paired_tune.csv) and [HOLD](paired_hold.csv) tables.
