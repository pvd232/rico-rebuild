# Aligned Hopfield: paired finishing pass — closed

Actions run `36343324983` completed the five predeclared recipes on each of two frozen split protocols. Every recipe used the same response-only donor architecture, decoder-aware standardized observed-effect keys, Family64 queries, three seeds (123457–123459), and 180 updates. No priors, donor values, control-state predictions, split memberships or evaluation targets were rebuilt. All candidate gene-shift scales stayed at 1.0.

## Results

| Recipe | Original mean TUNE | Original mean HOLD | Expanded mean VAL | Expanded mean TEST |
|---|---:|---:|---:|---:|
| Aligned lower-MSE baseline | 0.339683073 | 0.569312856 | 0.641738827 | 0.591567752 |
| Half MSE (ratio 0.05) | 0.339223823 | 0.568954652 | 0.641580203 | 0.591052969 |
| Double MSE (ratio 0.20) | 0.340139431 | 0.569339556 | 0.641644521 | 0.591918921 |
| Teacher multiplier 1.2 | 0.339953111 | 0.569381018 | 0.641682892 | 0.595018618 |
| Training temperature 0.065 | 0.339678213 | 0.569913020 | 0.641199144 | 0.595236871 |

Baseline: initial FIT MSE/KL parameter-gradient norm ratio 0.10, teacher multiplier 1.4 and training temperature 0.041. Each alternative changes one declared lever. Numerical MSE weights were calibrated separately on each candidate/split at canonical FIT initialization and held fixed over seeds and epochs. All means are means of per-seed scores, not predictions averaged across models.

Both cohorts froze their complete validation rankings before either new test-truth array was read. Prior test outcomes are already part of the research history. New candidates were compared with the existing per-split preset by validation alone; a tie or regression would retain the incumbent. The older expanded incumbent included shift scale 0.75; it was not silently treated as this new shift-1.0 panel baseline.

## Final split presets

| Split | Selected recipe | Mean validation PD | Canonical test PD | Mean test PD |
|---|---|---:|---:|---:|
| original | mse_double | 0.340139431 | 0.570014907 | 0.569339556 |
| expanded | baseline | 0.641738827 | 0.591380221 | 0.591567752 |

## Verification and provenance

All 30 fits completed. The three original baseline checkpoints, policies and prediction matrices exactly reproduced the user-adopted `aligned_mse` preset. Every selected validation/test prediction matrix and every saved FIT-fitted key transform passed fresh-process exact replay: 60 prediction matrices in total. Saved checkpoint loss weights and training settings were checked against their recorded contracts. Per-epoch FIT/TUNE loss and gradient ledgers (epochs 0–180) are preserved.

Verified model snapshot: `40091d20314be7cbaaadb1c76be7877060b780af7d19d1c988ec81ef3af43ea7`.

The complete numeric presets, three checkpoint and prediction references per replacement, key-transform references, input hashes and parent manifests are indexed in `provenance/response_objective/paired_finishing_pass/closeout.json`. The discoverable two-split go-forward index is `configs/frozen_asymmetric_hopfield_split_presets_2026-09-27.json`. Earlier accepted manifests are preserved as historical provenance, not deleted or rewritten to disguise changes.

These are bounded developmental outcomes on the canonical RICO assay, not native TxPert paper-table scores or independent statistical confirmation. Cross-protocol development had already exposed 22 original-HOLD genes through released validation. No new candidates, scalar calibrations, upstream refits or architecture changes were launched after the registered panel. This finishing search is closed.

## Target accounting and preserved alternatives

The original validation-selected preset (MSE ratio0.20) has canonical HOLD
0.570014907 but mean HOLD0.569339556. Thus the canonical seed crosses0.570,
while the requested literal mean0.570 threshold is not reached. The mean gain
over the accepted aligned baseline is only0.000026700; do not describe it as a
substantial improvement. Expanded lower-MSE mean TEST is0.591567752, retaining
approximately0.591 without restoring donor Family64. Its mean validation is
0.641738827, above the preceding calibrated KL preset's0.641488639.

The warmer-training-softmax recipe scores original mean HOLD0.569913020 and
expanded mean TEST0.595236871. The expanded less-soft teacher scores0.595018618.
These are observed alternative outcomes, not the validation-selected presets.
The five-arm tables and complete verified checkpoints are retained; no test-based
selection criterion was introduced after seeing those numbers. The warmer recipe
also remains strictly below0.570000 on original mean HOLD, despite rounding to
0.570 at three decimals. No additional search was launched to force either goal.

Independent NumPy float64 rescoring of both final presets exactly reproduced
all six per-seed validation/test scores. Results are in independent_rescore.json.

## Execution-status qualification

The training/replay/Viper-publication step succeeded. The overall Actions run is
marked failed solely because the later, redundant GitHub artifact upload hit the
repository's artifact-storage quota. No training or verification failed, and all
251 model/data/evidence files were already verified in Viper Cloud. No existing
GitHub artifacts were deleted. The finishing phase now relies on its mandatory
verified Viper archive instead of retrying the unavailable duplicate upload.
