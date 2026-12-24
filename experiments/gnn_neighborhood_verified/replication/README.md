# Response initialization wins the matched HOLD comparison

**G reached 0.633202 mean HOLD Pearson across 272 perturbations.** It beat SVD256 by 0.003123 and matched Family64 by 0.001830. The ordering held for every seed. All three students used the same v2 heterogeneous graph. This comparison measures the effect of changing the starting student projection.

| Initialization | 123464 | 123465 | 123466 | Mean HOLD | Δ vs U |
| --- | ---: | ---: | ---: | ---: | ---: |
| G · FIT response PCs | 0.632128 | 0.633875 | 0.633602 | **0.633202** | +0.003123 |
| H · matched Family64 | 0.630634 | 0.630634 | 0.632847 | 0.631372 | +0.001293 |
| U · SVD256 | 0.629678 | 0.630623 | 0.629936 | 0.630079 | — |

The [selection lock](lock.json) chose G before HOLD scoring. G gained 0.002451, 0.003252 and 0.003666 over U in seed order. Against historical protocol references, G scored about 0.001100 above R+180 (0.632102) and 0.000612 below the older native-width ridge Family64 model (0.633814). Those runs used different recipes. H repeats 64 standardized ridge axes four times at initialization, then trains all 256 columns. Its starting nearest FIT donor matched the original ridge estimator on [82 of 82 TUNE queries](family.json).

## How broadly did G help?

G improved 150 of 272 perturbations over U, with a median paired change of +0.000675. Its descriptive paired 95% interval for the mean was [−0.000992, +0.007479]. Removing the five largest gains leaves +0.000003. Removing the five largest gains and losses leaves +0.001864. These sensitivities describe the tails. All observations count toward the primary result. H beat G on 152 individual perturbations despite its lower mean score.

| Largest G gains over U | Δ | Largest G losses vs U | Δ |
| --- | ---: | --- | ---: |
| RNMT | +0.273850 | RBX1 | −0.120617 |
| WDR43 | +0.172611 | EXOSC10 | −0.116086 |
| RBM19 | +0.135634 | PPP1R11 | −0.096671 |
| HEATR1 | +0.133721 | YEATS2 | −0.083390 |
| VPS29 | +0.132894 | CENPC | −0.070933 |

| HOLD subgroup | U | G | H | G − U |
| --- | ---: | ---: | ---: | ---: |
| Previously selected eight | 0.539799 | 0.588573 | 0.547209 | +0.048774 |
| Other 264 | 0.632815 | 0.634554 | 0.633922 | +0.001740 |
| STRING covered, 267 | 0.637007 | 0.640472 | 0.638894 | +0.003466 |
| STRING missing, 5 | 0.260136 | 0.244956 | 0.229676 | −0.015179 |

The selected eight were identified in earlier HOLD analyses. The five missing profiles have very little precision. This split has informed development, so these results are exploratory.

## Evidence

The [full HOLD report](hold.json) includes paired query bootstrap intervals, medians, tails and seed results for every contrast. The [paired scores](paired.csv) provide all nine scores per perturbation and three seed-averaged differences. An independent correlation calculation agreed within 1.23 × 10⁻¹⁵ across all 2,448 values. The [TUNE report](tune.json) includes the injection diagnostic, the two fresh seeds and all checkpoint receipts. See [methods and validation](METHODS.md) for scoring and provenance.
