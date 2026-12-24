# Does a stronger process loss help the dynamic graph?

**Keep the dynamic masked model as the reference for this comparison.** Increasing the process weight improved the auxiliary task. Neither stronger weight beat the masked-only model on mean HOLD. At weight 0.30 all three seeds improved on TUNE, but only one improved on HOLD. Response64 remains the highest HOLD mean among these comparisons.

## Question and decision rule

The [fixed-graph study](SHARED.md) left two questions open. Would refreshing the donor graph let process supervision change which values the model borrows? Was a weight of 0.01 too small to influence the shared projection? We tested the two stronger weights against both the [dynamic masked baseline](WIDE.md) and a shuffle at the same weight. An improvement over both would support a contribution from the correspondence between each query and its process targets.

## Results

Each score averages per-perturbation Pearson correlations of response changes across 5,000 genes, then averages the three seeds. The last column gives the median ratio of weighted process gradient norm to MIL gradient norm on the shared projection, sampled on the first minibatch of each epoch (48 samples per arm).

| Configuration | TUNE | HOLD | Process / MIL |
|---|---:|---:|---:|
| Dynamic masked only | 0.665841 | 0.626227 | — |
| Real 0.01 | 0.665681 | 0.626157 | 2.28% |
| Real 0.10 | 0.665636 | 0.626182 | 22.30% |
| Shuffled 0.10 | 0.665566 | 0.626083 | 22.71% |
| Real 0.30 | 0.666196 | 0.626170 | 65.36% |
| Shuffled 0.30 | 0.665812 | 0.625988 | 68.55% |
| Response64 | 0.665515 | 0.629416 | — |
| Control64 | 0.664330 | 0.627295 | — |

### Paired HOLD differences

| First minus second | Mean difference | Paired 95% interval | Seeds favoring first |
|---|---:|---:|---:|
| Real 0.01 − masked only | −0.0000699 | [−0.0002288, +0.0000820] | 0/3 |
| Real 0.10 − masked only | −0.0000446 | [−0.0003524, +0.0002064] | 1/3 |
| Real 0.10 − shuffled 0.10 | +0.0000988 | [−0.0001166, +0.0003135] | 2/3 |
| Real 0.30 − masked only | −0.0000565 | [−0.0005828, +0.0004928] | 1/3 |
| Real 0.30 − shuffled 0.30 | +0.0001823 | [−0.0001450, +0.0005452] | 2/3 |

At 0.30, real targets beat shuffled targets on 152 of 272 HOLD perturbations and beat masked only on 131. The shuffled control itself fell 0.000239 below masked only. A real-over-shuffle advantage can therefore coexist with a slight loss relative to omitting the head. Every interval above includes zero. These comparisons leave small effects in either direction plausible.

The mean final process cosine loss fell from 0.414 at 0.01 to 0.384 at 0.10 and 0.354 at 0.30. Shuffled targets reached 0.621 and 0.582 at the stronger weights. At 0.30 the last sampled process gradient averaged 86.84% of the MIL gradient norm across seeds. Its median cosine with the MIL gradient over all 48 samples was −0.026. The larger loss weight clearly reached the encoder. The sampled norms and angles alone cannot establish the share of an optimizer update or explain why response prediction changed so little.

## Methods

We reused seeds 123464, 123465 and 123466, the 32-pass learning-rate schedule and fixed epoch 16. All 15 new fits used SVD256 and refreshed similarities from the trainable annotation projection. Each minibatch used the current graph scores for masked reconstruction with weight 0.10. The training loss added the specified weight times the process cosine loss. A separately seeded head projected the clean 256-dimensional codes onto 2,981 activity targets. The scorer removed the head for prediction.

We reused the [original shuffle](shared.py) within exact nonzero-count strata. Of 1,703 FIT rows, 1,404 had nonzero targets. The same permutation changed 1,214 covered target vectors. The 0.01 arm bridges to the earlier study. Only 0.10 and 0.30 have paired dynamic shuffles.

The scoring host replayed each checkpoint on 82 TUNE and 272 HOLD perturbations, checked saved TUNE predictions, and used the existing reliability adjustment. HOLD outcomes stayed on that host. We averaged paired differences across seeds within each perturbation, then resampled perturbations 20,000 times with seed 1221. Intervals are conditional on these three seeds. Repeated use of HOLD and multiple unadjusted comparisons make this exploratory.

## Inputs and provenance

Run ID: `milgain-1221-1453`

This direct L4 run used the earlier study's execution path outside VIPER. [Training code](gain.py) at `b559ec0c` reproduced the staged training files. The [audit](gain_report.py) checks the input manifest, priors, configuration, basis, teacher initialization and all 16 mask streams against [wide.zip](archives/wide.zip). It matches each head initialization, target mapping and assignment to [shared.zip](archives/shared.zip) and verifies the first sampled MIL and reconstruction gradient norms match within seed.

| Evidence | SHA-256 |
|---|---|
| Staged code | `2c575aff186fa344ead36882f0fb38ddc66a344a60aa1018013c985da8d97c0d` |
| Input manifest | `c9122436998225d5239790404fa98c0540fcbffd512330323ff6531db60a6b1c` |
| Priors | `112f962344d880ee80acf1e623aa5c7374a9560956fedda9be207e6536a8ff94` |
| [Score archive](archives/gain.zip) | `f3bb9166bf3488be2b119be1e864ade98447ce542c3043ac316a20e81e6d77ee` |

The archive includes per-perturbation scores, assignments, training histories, gradient samples, replay checks, generated drivers and checkpoint digests. The full checkpoint bundles matched independently on the scoring host and Mac. The 15 temporary workers, their disks and live staging copies were removed. The original scoring VM retained its existing schedule.

## Reproduction

From the repository root, regenerate the [report](gain.json) and compare it byte for byte.

```sh
python -m experiments.mil_residual_20261221.gain_report > /tmp/mil-gain-report.json
cmp /tmp/mil-gain-report.json experiments/mil_residual_20261221/gain.json
```

To regenerate the training package, choose a fresh destination and run these commands from the repository root.

```sh
python -m experiments.mil_residual_20261221.shared /tmp/mil-gain/arm
python -c 'from pathlib import Path; from experiments.mil_residual_20261221.gain import prepare; prepare(Path("/tmp/mil-gain/arm"))'
```

Use the generated package from its parent directory with `python -m arm.raw_fit WORKSPACE OUTPUT SEED ARM`. The five arm names are `low256`, `mid256`, `smid256`, `high256` and `shigh256`. Replay on the scoring host with the corresponding generated library and package parent first on `PYTHONPATH`, using `python -P -m arm.raw_score --arm ARM`.
