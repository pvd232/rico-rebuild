# Hopfield representation and retrieval sweep

## Results

| Comparison | Final FIT loss | TUNE Pearson Δ | HOLD Pearson Δ | Paired HOLD change | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Family64 reference | 1.430415 | 0.650270 | 0.604174 | — | — |
| Ridge 1 | 1.074166 | 0.543007 | 0.481594 | -0.122580 | [-0.143070, -0.102127] |
| Ridge 1,000 | 1.206909 | 0.638408 | 0.585342 | -0.018832 | [-0.029107, -0.009439] |
| Family128 | 1.311617 | 0.655127 | 0.604388 | +0.000214 | [-0.002881, +0.003268] |
| 10–100 donors | 1.430415 | 0.647959 | 0.603178 | -0.000996 | [-0.003211, +0.001153] |

Final FIT loss is the mean training objective after 180 updates. TUNE and HOLD scores use the selected checkpoints. Reducing the annotation ridge penalty lowered the final FIT loss and reduced TUNE and HOLD Pearson Δ in each seed. This pattern is consistent with overfitting. The largest drop occurred at penalty 1. In this supervised representation, the data favor strong regularization among the tested settings. The experiment does not isolate the mechanism responsible for the drop.

Every restricted run selected 100 donors, the upper boundary. Mean TUNE Pearson Δ rose from 0.638674 at 10 donors to 0.647959 at 100. All three seeds retained temperature 0.070. Seed 123457 changed its selected epoch from 40 to 30. This comparison therefore includes checkpoint selection as well as the donor restriction.

Family128 led on TUNE in all three seeds. Its mean HOLD advantage was about 0.00021 and the sign changed across seeds. The paired interval includes zero. Seed 123458 moved from epoch 40 to 50. The other two selected the same epochs as the reference. We retain Family64 as the reference for this sweep and report the wider model alongside it.

## Design before execution

We use the [6,766-column model](../hopfield_keywords_20261220/JOURNAL.md) as the paper baseline. We compare one change at a time using the same FIT, TUNE and HOLD assignments and seeds 123457, 123458 and 123459. We keep the 19 control programs, 210-program signed dictionary, 64-dimensional donor keys, 5,000-gene measured values, teacher, calibrated loss coefficients and optimizer fixed. The SVD uses FIT perturbation means throughout.

| Arm | Absolute ridge penalty | Family coordinates | Donor candidates |
|---|---:|---:|---|
| Reference | 100,000 | 64 | 200–1,600 |
| Weak ridge | 1 | 64 | 200–1,600 |
| Intermediate ridge | 1,000 | 64 | 200–1,600 |
| Wider query | 100,000 | 128 | 200–1,600 |
| Restricted retrieval | 100,000 | 64 | 10, 25, 50, 100 |

Family128 extends the same centered and whitened FIT response frame. The extra 64 coordinates occupy previously unused inputs, preserving initial weights and donor inputs. The restricted grid changes only TUNE selection and subsequent inference. FIT uses all non-self donors. Each arm selects its epoch, donor count and temperature policy by TUNE Pearson Δ. We compare mean scores and paired differences against the reference. HOLD outcomes are excluded from selection. Intervals resample perturbations after averaging matched seed differences, conditional on the three seeds. These exploratory comparisons share a baseline.

The [run script](run.sh) uses the original VIPER preparation, training and evaluation stages. We reuse the three expanded baseline runs and request candidate runs with metric verification for the twelve new fits. The benchmark confirmation pass is separate.

## Which donor counts did TUNE favor?

For each restricted count we take the best TUNE score over 19 checkpoints and five temperature policies per seed. The deployed policy for each seed maximizes the same metric across the entire grid. Only that selected policy was evaluated on HOLD.

| Donors | Seed 123457 | Seed 123458 | Seed 123459 | Mean TUNE |
|---:|---:|---:|---:|---:|
| 10 | 0.641874 | 0.636166 | 0.637982 | 0.638674 |
| 25 | 0.645092 | 0.640345 | 0.644628 | 0.643355 |
| 50 | 0.647397 | 0.643154 | 0.647789 | 0.646113 |
| 100 | 0.649107 | 0.644987 | 0.649783 | 0.647959 |

## Post hoc retrieval diagnostics

For each seed we reconstructed weights from the archived query and donor embeddings on CPU. Effective donor count is the reciprocal of the sum of squared weights per query, averaged across HOLD perturbations and seeds. The top-donor column counts HOLD queries for which all three seeds agree. Profile stability averages per-query Pearson correlations over all three seed pairs. Neither agreement nor stability measures accuracy.

| Comparison | Effective donors | Same top donor / 272 | Profile stability | POP4–RPP14 input L2 | POP4–RPP14 predicted r |
|---|---:|---:|---:|---:|---:|
| Family64 reference | 105.04 | 65 | 0.985984 | 0.064716 | 0.99999874 |
| Ridge 1 | 120.24 | 16 | 0.911622 | 1.246258 | 0.98185594 |
| Ridge 1,000 | 104.07 | 72 | 0.975077 | 0.206899 | 0.99998753 |
| Family128 | 92.92 | 49 | 0.977319 | 0.096576 | 0.99999932 |
| 10–100 donors | 43.79 | 56 | 0.975072 | 0.064716 | 0.99999924 |

The observed profiles for POP4 and RPP14 correlate at 0.617570. This pair was identified during earlier analysis. It illustrates a limitation and did not enter model selection.

## VIPER run ledger

| Comparison | Seed | Epoch | Donors | Temperature | TUNE | HOLD | Run ID |
|---|---:|---:|---:|---|---:|---:|---|
| Family64 reference | 123457 | 40 | 400 | `fixed_070` | 0.650598 | 0.602827 | `01MAB5GMDS6VVA52DZP7KH08YR` |
| Family64 reference | 123458 | 40 | 800 | `fixed_070` | 0.648069 | 0.603620 | `01MAB5GNX5Z38NVSSG93TGM7YC` |
| Family64 reference | 123459 | 50 | 600 | `fixed_070` | 0.652142 | 0.606075 | `01MAB5GPD9ZQ43TSN91J9P6HQ9` |
| Ridge 1 | 123457 | 20 | 1600 | `fixed_055` | 0.546449 | 0.472672 | `01MAB77QD56K0RFBDGQ1YCMA68` |
| Ridge 1 | 123458 | 30 | 1600 | `fixed_055` | 0.547447 | 0.486842 | `01MAB77QC7W5CGY1V36TTVJX54` |
| Ridge 1 | 123459 | 30 | 1600 | `fixed_070` | 0.535124 | 0.485269 | `01MAB77QD67FEHSG4DJ3KXGWHD` |
| Ridge 1,000 | 123457 | 40 | 1600 | `fixed_070` | 0.636874 | 0.585613 | `01MAB7BN3WAR1VBQT6SD5QBN2R` |
| Ridge 1,000 | 123458 | 30 | 800 | `fixed_070` | 0.637617 | 0.586305 | `01MAB7BYNAC3ZAWAJC3439KAFH` |
| Ridge 1,000 | 123459 | 30 | 600 | `fixed_070` | 0.640731 | 0.584109 | `01MAB7C0PB0H2E12MH95NMJHZR` |
| Family128 | 123457 | 40 | 1600 | `fixed_055` | 0.654966 | 0.604203 | `01MAB7NTP26WV6NHVK7PN2MEBF` |
| Family128 | 123458 | 50 | 1600 | `fixed_055` | 0.655744 | 0.605479 | `01MAB7NV9J5VS3TMBW4M6ZC457` |
| Family128 | 123459 | 50 | 600 | `fixed_070` | 0.654671 | 0.603481 | `01MAB7NT9PA75226MXC48FC1KQ` |
| 10–100 donors | 123457 | 30 | 100 | `fixed_070` | 0.649107 | 0.600332 | `01MAB7FP2VRZP74T4HZJE44P4H` |
| 10–100 donors | 123458 | 40 | 100 | `fixed_070` | 0.644987 | 0.604045 | `01MAB7G3QHYZKJ8CS975VTQR7B` |
| 10–100 donors | 123459 | 50 | 100 | `fixed_070` | 0.649783 | 0.605157 | `01MAB7G6KTCAEGS2204WXCZAJJ` |

| Query inputs | VIPER preparation |
|---|---|
| Family64 reference | `01MAB5FFGQXBND80PB518J9GXN` |
| Ridge 1 | `01MAB723BNY7Q5QSFN66NXTV1F` |
| Ridge 1,000 | `01MAB73G24N71WH8E26G6SXHQS` |
| Family128 | `01MAB7MB30G4WA4EDJ8WEASVE0` |

Restricted retrieval reused the reference inputs. The [result file](results.json) records input hashes, source revisions, loss weights, checkpoint digests, selection artifacts, per-seed scores and paired differences. The [archive index](archives.json) identifies the parent archives and the private VIPER records, including saved predictions, training state, complete candidate grids and verification logs.

## Verification and recovery

All scores use mean per-perturbation Pearson correlation over 5,000 expression changes. Every selected HOLD metric passed VIPER’s exact comparator. Independent CPU float64 rescoring agreed within 1e−12. The three restricted runs reproduced all 181 FIT objective measurements of their respective baseline runs exactly. The paired 95% intervals use 10,000 percentile bootstrap draws over 272 HOLD perturbations, with NumPy seed 123457. They carry no adjustment for multiple comparisons.

The first preparation launch lacked a manifest in the sparse checkout. We restored it from the parent archive and verified its Git object. VIPER then stopped Family128 preparation `01MAB74WXAPTYYH6F475GQC2ZM` because recomputing existing coordinates under the CUDA workspace setting produced a maximum absolute difference of 2.38e−7. We checked that the original mean and projection matched exactly, checked numerical agreement of the recomputed coordinates, and retained the original target in the first 64 positions. The final audit verified those first 64 query features bit for bit on FIT, TUNE and HOLD.

The [original sweep commit](https://github.com/pvd232/rico-rebuild/commit/ef50b89c507e963b587a5908fd3ade389191e93b) produced both ridge comparisons and restricted retrieval. [The Family128 correction](https://github.com/pvd232/rico-rebuild/commit/ac30ea892c4b3db188b3168cf7c5bad07060e132) affects only the width check. The private archive contains the failed preparation, successful runs, reproduction commands and `sweep/score.py`. Restore the parent Hopfield, replay and keyword archives in the recorded workspace and the MIL dependency in its original workspace. For a fresh run use the final code, the frozen manifest and the pinned annotation ZIP, with the environment variables listed in [run.sh](run.sh).

For both revisions, Ruff check, Ruff format check and Pyrefly passed on 292 active Python files with zero findings or errors (exit 0). The 38 targeted tests passed (exit 0). The separate scan of 49 archived Python files repeated the earlier 629 Ruff findings, 37 files needing formatting and 527 Pyrefly errors (exit 1 for each scan). Both sets of full reports and file lists are stored with the run archive.

## Relation to the earlier BAMI proposal

The original comparison changed several components together. Each row below gives its status relative to the 6,766-column RICO paper baseline.

| Component | Setting here | Separate comparison |
|---|---|---|
| Annotations | 6,766 columns | [Historical keyword filter](../hopfield_keywords_20261220/JOURNAL.md) |
| Control programs | Original 19 | NB10, linear double and Poisson clip remain separate experiments |
| SVD observations | FIT perturbation means | Individual-cell residuals remain open |
| Response dictionary | Signed thresholding and ridge, 210 programs | Direct SVD basis remains open |
| Annotation regression | Penalties 100,000, 1,000 and 1 | Tested here |
| Family supervision | Separate FIT response frame, 64 or 128 coordinates | First dictionary coordinates remain open |
| Encoders and activation | Shared encoder, SiLU and LayerNorm | Separate encoders and GELU remain open |
| Retrieval | Standard and restricted donor counts | Tested here |
| Values | Measured 5,000-gene responses | Compressed 210-coordinate values remain open |
| Objective | Teacher KL plus matched gene MSE | [Earlier loss comparisons](../hopfield_loss_ablation_20261220/JOURNAL.md) used 6,757 columns. Coordinate-space MSE remains open |
| Model selection | TUNE-selected checkpoint and retrieval policy | Final epoch remains open |
| Evaluation | Global-control response | Matched-control scoring addresses a different target |

The direct ridge prediction baseline would bypass retrieval entirely. The ridge penalty experiments here retain retrieval and change only the input transformation.
