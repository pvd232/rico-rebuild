# PPI112 in SVD256 donor retrieval

[Scores by seed and donor diagnostics](retrieval.json) · [VIPER receipt](retrieval-receipt.json) · [Replay archive](archives/retrieval.zip)

This inference sweep reuses the three old and three rebuilt baseline checkpoints, seeds 123464–123466, epoch 16, original process pooling and PPI messages enabled. The comparison follows the donor swap in 01MAD2BW86Y5D1M8EZT0CG46HP and uses the same rebuilt targets as 01MAD1MSW5VMMZ402T6JJVX9PD. All twelve original-condition TUNE and HOLD arrays matched their saved predictions exactly.

## Weight sweep

The multiplier rescales the last 112 coordinates on both sides of retrieval before jointly normalizing them with SVD256. The fitted family-to-interaction scale, final projection, query encoder, graph relations, process decoder and residual reliability remain fixed. These multipliers are relative to learned scales. A value of zero retains PPI in the encoder. Intervals cover paired changes against weight 1 from 20,000 resamples of queries after averaging seeds. Each interval conditions on these checkpoints. HOLD and the eight largest losses were previously inspected. The comparisons are exploratory and the intervals have no adjustment for multiple comparisons.

| Multiplier | TUNE | TUNE change and 95% interval | HOLD | HOLD change and 95% interval | Eight HOLD | Effective donors on eight |
|---|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.658629 | -0.002818 [-0.012988, +0.007014] | 0.626400 | +0.003678 [+0.000026, +0.007635] | 0.383965 | 195.0 |
| 0.25 | 0.660752 | -0.000695 [-0.008305, +0.006397] | 0.625823 | +0.003101 [+0.001090, +0.005292] | 0.359964 | 261.4 |
| 0.50 | 0.661451 | +0.000004 [-0.004007, +0.003661] | 0.624197 | +0.001475 [+0.000570, +0.002447] | 0.346640 | 252.7 |
| 0.75 | 0.661528 | +0.000081 [-0.001385, +0.001441] | 0.623267 | +0.000545 [+0.000209, +0.000907] | 0.341768 | 247.3 |
| 1.00 | 0.661447 | +0.000000 [+0.000000, +0.000000] | 0.622722 | +0.000000 [+0.000000, +0.000000] | 0.339834 | 242.3 |
| 1.25 | 0.661356 | -0.000091 [-0.000912, +0.000778] | 0.622383 | -0.000339 [-0.000584, -0.000113] | 0.339080 | 238.5 |
| 1.50 | 0.661289 | -0.000157 [-0.001511, +0.001256] | 0.622164 | -0.000558 [-0.000987, -0.000169] | 0.338840 | 235.0 |
| 2.00 | 0.661218 | -0.000228 [-0.002198, +0.001808] | 0.621913 | -0.000809 [-0.001490, -0.000195] | 0.338948 | 227.2 |

The largest TUNE mean is at 0.75, ahead of 1.0 by 0.000081. One seed improved. At 0.5 TUNE moves by +0.000004 and HOLD improves for each seed. At zero, TUNE drops in all three seeds. Keep 1.0 as the existing reference and use 0.5 for a matched training comparison.

## Why the probabilities spread out

For donor probabilities w before the residual adjustment, the effective count is 1 / sum(w²). All runs have 1,703 available donors. The eight selected queries saw the mean maximum projected cosine drop from 0.76475 to 0.57915. Their mean donor cosine moved from 0.02013 to 0.01859. The best score therefore stood 6.76 temperature units above the mean originally and 5.10 after rebuilding. The mean maximum probability fell from 14.10% to 4.83%. Using the old temperature in the rebuilt model produces 243.9 effective donors. Temperature alone cannot explain the observed increase.

| PPI112 in query | PPI112 in retrieval | Old effective count | Rebuilt effective count |
|---|---|---:|---:|
| Off | Off | 161.45 | 159.64 |
| On | Off | 96.77 | 195.04 |
| Off | On | 178.25 | 252.46 |
| On | On | 47.62 | 242.32 |

The extra query-off rows are diagnostics only. With both explicit blocks masked, the mean counts are close. With the trained query active, adding the direct retrieval features concentrated probability in the old model and dispersed it after the rebuild. The direct retrieval effect shifted by about 96 donors. The remaining difference was already present with retrieval PPI masked. This contrast is conditional on the query path and the retrained models. The physical PPI features, training tensors and learned representations changed together. The experiment leaves their upstream contributions unresolved.

The fitted PPI-to-SVD scale ratio averaged 2.983 originally and 1.640 on the rebuild. PPI accounted for 92.7% and 82.5% of squared identity norm before projection for the eight queries respectively. These are feature magnitudes, not fractions of model performance.

## Individual losses

RNMT, GFER and CDC123 together explain 77.0% of the net increase in effective count. SRBD1 lost accuracy while its effective count decreased. Ranking matters alongside concentration.

| Query | Old count | Rebuilt count | Rebuilt at zero retrieval PPI | Old top donors in seed order | Rebuilt top donors in seed order |
|---|---:|---:|---:|---|---|
| ZCRB1 | 7.0 | 148.2 | 97.8 | SNRNP25, SNRNP25, SNRNP25 | UTP23, UTP23, PDCD7 |
| MTPAP | 22.1 | 88.3 | 27.2 | LRPPRC, LRPPRC, LRPPRC | TUT1, TUT1, TUT1 |
| GFER | 18.8 | 396.4 | 497.0 | TIMM8A, TIMM13, TIMM13 | UBE2M, UBE2M, CUL3 |
| ELP5 | 14.6 | 182.1 | 79.6 | ELP3, ELP6, ELP6 | ELP2, CIAO1, ELP2 |
| SRBD1 | 89.6 | 37.4 | 53.2 | CINP, CINP, CINP | NOP16, URB2, URB2 |
| RNMT | 185.7 | 715.0 | 309.2 | CMTR1, CMTR1, CMTR1 | POLR2A, POLR2D, CMTR1 |
| SAP18 | 28.0 | 64.2 | 147.5 | RNPS1, RNPS1, RNPS1 | SNIP1, PNN, SRSF1 |
| CDC123 | 15.0 | 306.9 | 348.8 | EIF2B2, EIF2B2, EIF2B4 | SEC61B, UBE2H, UBE2H |

## Reproduction

The archive includes the source digests, replay and analysis code, all per-query sweep scores, diagnostic summaries and logs. Run setup.sh from the private worker directory with the pinned runtime, donor_digest.json and donor_download.py. run.sh appends measure.py to the archived prediction loader. attrib.py reconstructs cosine scores in float64. The maximum absolute difference from saved probabilities was below 0.0000014. analysis.py checks matched seeds and both splits against the parent score archives. The path and component substitutions are sensitivity analyses. Cross-model coordinate swaps have limited interpretation because latent axes changed. The within-checkpoint masks above avoid that alignment assumption. VIPER records this as an artifact archive. The new metrics have no separate certification.

### Verify the saved scores on CPU

The ZIP includes the original VIPER archive, its manifest and the five parent files needed for the score checks. Extract the ZIP into a fresh directory. From that directory, run the following commands with NumPy available. The analysis checks all 12 baseline score rows and regenerates the score tables and donor diagnostics without a GPU.

```sh
tar -xf scores_ppi_retrieval.tar
cd weight-study
tar -xf results.tar
shasum -a 256 -c stats.sha
python3 analysis.py
```
