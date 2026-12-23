# Control supervision versus response supervision

## Final results

The table shows three-seed means of **single-model** Pearson Δ. The fixed columns preserve the planned identity comparison. The final columns apply the donor rule selected on Response64 TUNE to both identities. Each seed supplies one predictor. We average scores, never predictions.

| Architecture | Identity | Fixed TUNE | Fixed HOLD | Final TUNE | Final HOLD |
|---|---|---:|---:|---:|---:|
| MIL | Response64 | 0.667055 | 0.629752 | 0.667253 | **0.629966** |
| MIL | Control64 | 0.663329 | 0.626385 | 0.663507 | 0.626572 |
| Hopfield | Response64 | 0.653159 | 0.603735 | 0.653295 | **0.605000** |
| Hopfield | Control64 | 0.641457 | 0.603448 | 0.641751 | 0.604144 |

**MIL.** Retain the joint decoder and its donor weights. For the residual only, multiply each donor probability by the estimated signal fraction for that FIT perturbation, with a floor of 0.05. RICO estimates this fraction in projected cell coordinates by subtracting the estimated variance of the mean from the squared norm of the mean and dividing by that squared norm. Normalize each row and apply the original residual coefficient 0.75. The rule improves both identities in all three seeds. It assumes that precision in projected coordinates also helps when retrieving off-basis responses.

**Hopfield.** For each donor, compute the root mean square of its 5,000 gene values after subtracting that donor's mean across genes. Divide the donor probability by the square root of this RMS and normalize the row. Keep the chosen donors and their measured values fixed. This change reduces the influence of high-amplitude donors and improves both identities in all three seeds.

### Paired HOLD changes

Each interval resamples 272 perturbations 10,000 times after averaging paired seed differences per perturbation. A win means a positive change in that seed average. These intervals condition on the fitted models and this split. They do not capture architecture search or uncertainty from drawing another split.

| Contrast | Mean change | 95% interval | Wins |
|---|---:|---:|---:|
| Reliability weighting, MIL Response64 | +0.000214 | [+0.000133, +0.000311] | 205 |
| Reliability weighting, MIL Control64 | +0.000187 | [+0.000107, +0.000279] | 201 |
| Amplitude adjustment, Hopfield Response64 | +0.001265 | [+0.000808, +0.001736] | 172 |
| Amplitude adjustment, Hopfield Control64 | +0.000696 | [+0.000201, +0.001190] | 166 |
| Control64 minus Response64, fixed MIL | −0.003368 | [−0.007018, +0.000013] | 114 |
| Control64 minus Response64, final MIL | −0.003394 | [−0.007046, −0.000012] | 115 |
| Control64 minus Response64, fixed Hopfield | −0.000287 | [−0.007175, +0.006934] | 133 |
| Control64 minus Response64, final Hopfield | −0.000856 | [−0.007787, +0.006380] | 128 |

MIL Response64 scored 0.629765, 0.630118 and 0.630016. The lower Control64 mean held across all three MIL seeds, though the paired interval is close to zero at its upper edge. Hopfield shows a smaller gap with inconsistent sign across seeds. These results leave open whether the difference comes from the perturbation features, the auxiliary predictor, or their interaction with the architecture.

The auxiliary predictor itself had TUNE KL 0.519240 under Control64 and 0.474794 under Response64. Both use the same state targets. This observation argues against treating the identity substitution as a guaranteed improvement in state prediction. The two MIL arms started with matched random teacher parameters and shared minibatch order through their common training epochs. The selected epochs were 7, 9, 8 for Response64 and 12, 11, 13 for Control64.

### Evidence and stopping point

Freeze the two donor rules and all four variants here. The reported numbers describe the RICO split. Establishing an external ranking requires a matched evaluation. This run used the direct runner and has no VIPER certification.

From the repository root run `python experiments/mil_residual_20261221/four.py` with NumPy to regenerate [the summary](four.json) and [per-perturbation scores](four.csv) from [the archive](archives/four.zip). Seed columns 1, 2 and 3 correspond to 123464–123466 for MIL and 123457–123459 for Hopfield. The archive includes TUNE decisions, source fingerprints, selection histories, control identity metadata and per-seed scores. The [paired training archive](archives/paired_scores.zip) contains the original joint training histories.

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

## What Control64 means

Each QC-passing treated cell has coordinates in a bank learned from control cells. RICO whitens the coordinates using FIT and clusters the FIT cells into 64 states. Averaging smoothed assignments over cells bearing each perturbation gives the target distribution for that perturbation. This is a state measured **after perturbation**. It can reflect both pre-existing differences and changes caused by the perturbation.

The two identities share the same annotation matrix and the same 1,703 FIT rows. The ridge target is the only difference in the main identity fit. Response64 uses centered and whitened coordinates of FIT responses. Control64 uses the state distributions. Each of those distributions sums to one. The centered target and fitted Control64 training matrix both have numerical rank 63. The fitted identity has 2,041 distinct rows among 2,057 perturbations.

MIL also has a separate auxiliary path. The legacy variable named `control_family` was itself trained on FIT response coordinates. We refit that map on the same FIT control fractions, preserving its annotation, PPI and CORUM blocks. We then refit its distribution predictor, choosing its epoch by TUNE control KL. This compares two complete choices of identity supervision. It cannot isolate the main ridge from the auxiliary path. Hopfield uses the main map alone. All saved shifts used for prediction are zero.

The measured response values, response losses, FIT teacher observations and MIL graph response values are still necessary. Both models aim to predict the same response from a new perturbation. Neither learns a causal mapping from an observed pre-perturbation cell to its own future response.

## Reproduction from the prepared inputs

Use the prepared RICO workspace and the sensitivity library from the R1_100 experiment, based on commit `ac30ea892c4b3db188b3168cf7c5bad07060e132`. The library adapts the teacher constructor to the control width and stops the training runner before evaluation. The width remains 64. The paired MIL scorer and training commands are described in [the residual comparison](JOINT.md) and [the runner notes](README.md). Keep raw measurements, training runtime and checkpoints in private storage.

The experiment directory on the VM used the package name `arm` for this directory. It contains `work/priors.npz`, `work/targets_R.npz`, the recovered `work/sensitivity/R1_100` inputs, and `results/joint_SEED` from the paired experiment. Set `D` to the prepared workspace with `M`, `sensitivity/lib` and `sensitivity/R1_100`. Put the joint patched library first on PYTHONPATH during evaluation. Keep the benchmark truth outside training processes.

1. Run `python -m arm.temperature "$D" lock` on the joint checkpoints. Run `python -m arm.control_identity "$D"` once. It checks input hashes, reproduces both original ridge maps and writes the new identity and control predictor.
2. Run `python -m arm.control_mil "$D" "results/control_$seed" "$seed"` for 123464, 123465 and 123466. Each run initializes its own cell teacher. Run `python -m arm.temperature "$D" control` and then the same command with `score` to score both identities.
3. Run `python -m arm.hop_pair "$D" train "$seed"` for 123457, 123458 and 123459. Run `python -m arm.hop_pair "$D" tune` followed by the same command with `hold`. The Response64 TUNE scores reproduce the earlier R1_100 calibrated sweep for all three seeds.
4. For each of `hop` and `mil`, run `python -m arm.weights "$D" "$arch" tune` and then the corresponding `hold` command. This checks that the unchanged prediction reproduces the previous score vector.
