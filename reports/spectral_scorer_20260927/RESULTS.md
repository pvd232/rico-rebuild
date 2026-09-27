# Aligned spectral-G retrieval scorer results

Best HOLD remains **0.5798165064**, the calibrated original 5/4 scorer. Neither the cheap nine-pair probe nor matched retraining improves this result. The three retrained pairs were (6,4), (4,4), and (6,3); each uses the same scorer in training and inference. All 20 final rows replay exactly.

| Configuration | HOLD | TUNE |
|---|---:|---:|
| baseline_original | 0.5791774796 | 0.3480774938 |
| baseline_calibrated | 0.5798165064 | 0.3474403819 |
| q6_f4_e8_original | 0.5758773653 | 0.3487554377 |
| q6_f4_e8_calibrated | 0.5772274477 | 0.3485455987 |
| q6_f4_e12_original | 0.5765213892 | 0.3468797458 |
| q6_f4_e12_calibrated | 0.5779035579 | 0.3466790188 |
| q6_f4_e16_original | 0.5779923942 | 0.3470647436 |
| q6_f4_e16_calibrated | 0.5792267163 | 0.3469086374 |
| q4_f4_e8_original | 0.5771244743 | 0.3488914982 |
| q4_f4_e8_calibrated | 0.5772456594 | 0.3477405775 |
| q4_f4_e12_original | 0.5780380732 | 0.3478988073 |
| q4_f4_e12_calibrated | 0.5781409302 | 0.3467704144 |
| q4_f4_e16_original | 0.5790392823 | 0.3479749150 |
| q4_f4_e16_calibrated | 0.5790544203 | 0.3468962661 |
| q6_f3_e8_original | 0.5749867934 | 0.3483553503 |
| q6_f3_e8_calibrated | 0.5758856646 | 0.3477983821 |
| q6_f3_e12_original | 0.5766337997 | 0.3469048816 |
| q6_f3_e12_calibrated | 0.5775673260 | 0.3463560501 |
| q6_f3_e16_original | 0.5782305870 | 0.3470441528 |
| q6_f3_e16_calibrated | 0.5789836179 | 0.3465239271 |

Run [36303371829](https://github.com/pvd232/rico-rebuild/actions/runs/36303371829), source 672b117b0eff55bd6e9c8b8500cbdb31d0bd532e. The runner was restarted after it went offline; the experiment itself completed successfully. The probe is recorded separately in scorer_probe.json. HOLD selected candidates; original scoring population unchanged.
