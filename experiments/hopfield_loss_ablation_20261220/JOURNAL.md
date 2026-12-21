# Hopfield loss ablation · December 20, 2026

KL alone gave the highest mean TUNE Pearson Δ. On HOLD the calibrated objective averaged 0.60483 and KL alone averaged 0.60437. The difference changed sign across seeds, and its paired interval includes zero. Increasing the MSE weight tenfold and training on MSE alone both lowered HOLD scores for all three seeds. These results support keeping the donor KL term. They leave the benefit of adding a small MSE term to KL uncertain.

| FIT objective | Mean TUNE Pearson Δ | Mean HOLD Pearson Δ | HOLD change from baseline | Paired 95% interval |
|---|---:|---:|---:|---:|
| Calibrated baseline | 0.650686 | 0.604834 | Reference | — |
| KL only | 0.650955 | 0.604367 | -0.000467 | [-0.001437, +0.000508] |
| Equal gradient | 0.649990 | 0.601528 | -0.003306 | [-0.005773, -0.000926] |
| MSE only | 0.637512 | 0.594829 | -0.010005 | [-0.014614, -0.005462] |

## Experiment

On December 20, 2026 we asked how much the matched-response term contributes to the asymmetric Hopfield encoder. We trained nine encoders from fresh weights on one NVIDIA L4. Each objective used seeds 123457, 123458 and 123459. The comparison uses the three matched [calibrated replays](../paper_replay_20261220/README.md), whose checkpoints and prediction files reproduce the [October benchmark](../../models/asymmetric_hopfield.json) byte for byte.

The FIT objective combines donor KL divergence against the response teacher and mean squared error (MSE) between predicted and matched responses. The table gives the scalar coefficients applied before backpropagation. Single-term runs evaluate both quantities with the unused coefficient set to zero.

| Objective | KL weight | MSE weight |
|---|---:|---:|
| Calibrated baseline | 1 | 443.4873806627321 |
| KL only | 1 | 0 |
| Equal gradient | 1 | 4434.873806627321 |
| MSE only | 0 | 1 |

The [frozen calibration](../hopfield_certification_20261007/prepared/calibration.json) measured FIT gradient norms of 5.47172546 for KL and 0.00123379508 for MSE at initialization with seed 123457. The original multiplier gives the MSE gradient one tenth of the KL gradient norm there. Ten times that multiplier equalizes those two norms at the same reference point. We used the same coefficients for every seed. The ratio can change across seeds and during training.

### Controls and selection

All runs use the same [eight prepared input references](../hopfield_certification_20261007_inputs/runs/frozen/01M4BH34VA83GDRGGCXCM98N7J/model_inputs.json), including the benchmark split and truth. We held the control programs, matching, family features, donor keys, teacher, model architecture and data splits fixed. Each run used 1,703 FIT perturbations and 180 AdamW updates at a learning rate of 0.0002 and training temperature of 0.075.

At epoch 1 and every tenth epoch through 180, the [selection procedure](../../src/rico/domain/hopfield/asymmetric/training.py) scored eight donor counts and five temperature rules on 82 TUNE perturbations. TUNE selected each run’s checkpoint and retrieval policy. A different loss can therefore change the selected policy as well as the encoder. We evaluated the selected predictions on 272 HOLD perturbations. Earlier RICO development used HOLD, so these are development results.

Pearson Δ is the mean of the per-perturbation correlations between predicted and observed expression changes across 5,000 genes. We rescored the saved TUNE and HOLD arrays on CPU in float64 with [RICO's Torch evaluator](../../src/rico/metrics/pearson.py). The checkpoint retains the original training-time TUNE score, which can differ slightly in its last digits.

For each HOLD perturbation we subtracted the calibrated correlation for the same seed, then averaged the three paired differences. The 95% intervals use the 2.5th and 97.5th percentiles of 10,000 paired bootstrap resamples of the 272 perturbations, with NumPy seed 123457. They describe variation across perturbations conditional on these three seeds. They do not cover uncertainty from independently repeating model development.

## Selected checkpoints

| FIT objective | Seed | Epoch | Donors | Temperature rule | TUNE | HOLD | VIPER run ID |
|---|---:|---:|---:|---|---:|---:|---|
| Calibrated baseline | 123457 | 40 | 300 | `fixed_070` | 0.6510025 | 0.6029313 | `01MAAZ7KS6K0HFP23V48QAG6J7` |
| Calibrated baseline | 123458 | 40 | 800 | `fixed_070` | 0.6483378 | 0.6037712 | `01MAAZARYMMFT0X6KS3ZPGQD9D` |
| Calibrated baseline | 123459 | 50 | 1600 | `fixed_055` | 0.6527181 | 0.6077986 | `01MAAZE6FK6SYAG6WC8KT14GTR` |
| KL only | 123457 | 50 | 1600 | `fixed_055` | 0.6501996 | 0.6039729 | `01MAB2C6WE20JV2N4R38F8YYHP` |
| KL only | 123458 | 40 | 400 | `fixed_070` | 0.6490853 | 0.6026833 | `01MAB2G79B56MYMN1NCY3ZGA1Q` |
| KL only | 123459 | 50 | 1600 | `fixed_055` | 0.6535788 | 0.6064439 | `01MAB2M58VAEC5PDR218G46GA6` |
| Equal gradient | 123457 | 30 | 1600 | `fixed_055` | 0.6512811 | 0.5980293 | `01MAB2CQVDGWVYAARB7KZD0SDK` |
| Equal gradient | 123458 | 40 | 1600 | `fixed_070` | 0.6479761 | 0.6032687 | `01MAB2GTE11JTHMMB2WXT8V24W` |
| Equal gradient | 123459 | 40 | 1600 | `fixed_070` | 0.6507121 | 0.6032856 | `01MAB2MSHQDF5VT1ZETSG8JQ18` |
| MSE only | 123457 | 60 | 1600 | `fixed_070` | 0.6360819 | 0.5921606 | `01MAB2CRP6NRXHQ8TQWV308S0E` |
| MSE only | 123458 | 60 | 1600 | `fixed_070` | 0.6353979 | 0.5986085 | `01MAB2H278CBAVTE3D7WXZTF5K` |
| MSE only | 123459 | 70 | 1600 | `fixed_070` | 0.6410564 | 0.5937175 | `01MAB2N3P543TCNP2C6BMS7402` |

## Post hoc analysis of the selected checkpoints

The calibrated model had the lowest mean HOLD squared error. Removing the MSE term raised HOLD squared error in all three seeds, by 1.24% on average relative to the calibrated mean. For Pearson Δ, the seed-level differences changed sign. The paired interval for KL only versus calibrated includes zero. We specified no equivalence margin, so this comparison leaves open whether the difference is practically negligible.

| Training objective | FIT MSE | HOLD MSE | HOLD Pearson Δ | Fixed retrieval HOLD MSE | Fixed retrieval HOLD Pearson Δ |
|---|---:|---:|---:|---:|---:|
| KL only | 0.00240727 | 0.00271336 | 0.604367 | 0.00270659 | 0.600590 |
| Calibrated baseline | 0.00232564 | 0.00268015 | 0.604834 | 0.00268608 | 0.602041 |
| Equal gradient | 0.00222424 | 0.00273375 | 0.601528 | 0.00273417 | 0.599355 |
| MSE only | 0.00215817 | 0.00278374 | 0.594829 | 0.00278986 | 0.594315 |

Each cell averages three seeds. FIT MSE measures reconstruction of the matched responses with self-donors excluded at the training temperature. HOLD MSE compares the final predictions, including the control shift, with the benchmark targets. We compare objectives within each column because the targets differ between FIT and HOLD. For the last two columns we kept each selected encoder and applied a common softmax over all 1,703 FIT donors at temperature 0.075. The mean HOLD ranking persisted for both metrics. The runs still differ in their TUNE-selected epochs.

Relative to the calibrated baseline, MSE-only reduced FIT reconstruction error by 7.2% while raising HOLD squared error by 3.9%. Both MSE-only and the tenfold increase in the MSE coefficient reduced HOLD Pearson Δ in every seed. This pattern is consistent with overfitting the FIT reconstruction task. It does not establish which features of the training responses failed to transfer.

### How the calibrated losses interacted

We reconstructed initialization for each seed and compared it with that seed’s TUNE-selected checkpoint. We computed the [two FIT losses](../../src/rico/loss/hopfield/objective.py) and their gradients over all encoder parameters using the same 1,703 FIT rows. The coefficient λ stayed fixed at 443.4873806627321. Ratios and cosines below are arithmetic means of the three seed-level statistics.

| Quantity | Initialization | Selected checkpoint |
|---|---:|---:|
| Donor KL | 3.2544 | 0.8590 |
| Matched-response MSE | 0.003280 | 0.002326 |
| λ × MSE / KL | 0.447 | 1.202 |
| Norm of weighted MSE gradient divided by norm of KL gradient | 0.110 | 0.706 |
| Cosine between the two gradients | +0.471 | −0.915 |

| Seed | Selected epoch | Initial cosine | Selected cosine |
|---|---:|---:|---:|
| 123457 | 40 | +0.454 | −0.906 |
| 123458 | 40 | +0.458 | −0.907 |
| 123459 | 50 | +0.502 | −0.933 |

Both losses fell. KL fell proportionally faster, so the weighted loss ratio rose. The mean KL gradient norm fell from 5.761 to 1.092 while the mean weighted MSE gradient norm rose from 0.637 to 0.759. The gradients pointed in nearly opposite directions at selection. Partial cancellation can arise near a stationary point of a weighted sum. These two observations per seed cannot establish a monotonic trajectory, the contributions to AdamW updates, or a causal explanation for performance on HOLD.

### Evidence and reporting scope

[diagnostics.json](diagnostics.json) links the measurements to the [original runs](results.json) by VIPER run ID. We recomputed these exploratory diagnostics on the L4 after reviewing the ablations. The original VIPER runs recorded the combined training objective and HOLD Pearson Δ. The component gradients, reconstruction errors and common retrieval comparison are separate post hoc calculations.

We checked every selected checkpoint and HOLD prediction file against its recorded SHA-256 digest. For each selected epoch the reconstructed weighted loss exactly matched the corresponding VIPER measurement. The three reconstructed initial losses also matched. We calculated gradient norms and cosines in float32 and scored saved HOLD arrays in float64. For fixed retrieval we aligned the encoded queries to the saved perturbation order, applied the common donor weights to the saved donor values and added each query’s original shift.

The calibrated objective remains the historical reference. We report all four objectives, including the simpler KL-only variant. Earlier use of HOLD in development limits claims about performance on an untouched test set.

## VIPER evidence

We ran the [native training command](../../src/rico/commands/publish_hopfield_benchmark.py) at [8323d186](https://github.com/pvd232/rico-rebuild/commit/8323d1866bc521d90c09925bfffae6b6541593a1) with [VIPER 0.1.0a5](https://github.com/pvd232/viper/commit/a6bc9452a04796fa17397896903bdc13e8afd8bb), Python 3.13.15 and PyTorch 2.14.0+cu130. Three concurrent workers shared one L4. We reused the prepared inputs and ran training, donor memory, query encoding and HOLD evaluation for each candidate. The [baseline replay](../paper_replay_20261220/results.json) used RICO commit 671a72b8.

Each run records 181 FIT objective values, 19 TUNE selection measurements and one HOLD score. We checked the saved coefficients, seed, selected policy, perturbation and gene order, and target arrays. VIPER's exact comparator passed for every HOLD metric. CPU rescoring agreed with each recorded HOLD value to within 1e-12. We used `--candidate-only` to skip the separate independent benchmark rerun. The October benchmark remains pinned.

[results.json](results.json) records all twelve run IDs, source commits, weights, selected policies, scores, paired differences and SHA-256 digests. [archives.json](archives.json) identifies the private objects by generation and checksum. To recover the experiment, verify the digests and extract the parent, replay and ablation archives in that order at the original workspace path. The ablation archive contains the run directories, VIPER store additions, runtime records, event journals, benchmark declarations, checkpoints, resume states, predictions, and the analysis script `ablation/summarize.py`.

### Execution notes

The sparse checkout initially omitted the prepared manifest. We restored it from the original input archive and checked its Git identity. The first nine VIPER attempts at 301d8211 stopped at preflight because the configuration module imported the training loss module. We moved the objective choices into the configuration module and launched fresh experiment IDs. The archive retains these unsuccessful attempts separately. Only successful runs contribute to the results.

| Check | Active files (289) | Archived files (49) |
|---|---|---|
| Ruff check | Pass, 0 findings, exit 0 | Failed, 629 findings, exit 1 |
| Ruff format check | Pass, 0 changes, exit 0 | Failed, 37 files, exit 1 |
| Pyrefly | Pass, 0 errors, exit 0 | Failed, 527 errors, exit 1 |

All 36 targeted tests passed (exit 0). We reproduced the archived findings against 671a72b8. The archive retains full reports and file lists under `ablation/checks*`.

### Repeat the three arms

Use the [restored environment](../paper_replay_20261220/README.md#restore) with the ablation commit checked out and the original input manifest present. Choose fresh experiment IDs on subsequent runs.

```bash
export PYTHONPATH="$PWD/src" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
inputs=experiments/hopfield_certification_20261007_inputs/runs/frozen/01M4BH34VA83GDRGGCXCM98N7J/model_inputs.json
for seed in 123457 123458 123459; do
  for arm in kl_only equal_gradient mse_only; do
    python -m rico.commands.publish_hopfield_benchmark \
      --prepared --candidate-only --model-inputs "$inputs" \
      --seed "$seed" --objective "$arm" \
      --experiment-id "repeat_${arm}_${seed}"
  done
done
```
