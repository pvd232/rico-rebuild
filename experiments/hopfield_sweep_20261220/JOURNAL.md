# Hopfield representation and retrieval sweep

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
