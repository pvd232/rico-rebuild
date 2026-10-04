# Rank64 fixed-response-span comparison

Completed all three matched eight-pass fits. S64 constrains the learned program gene map to V=Q C, where fixed Q spans the existing 210-dimensional response basis and C is210x64. A3 retains a free5000x64 program map. All three A3 fits were reused.

| Seed | Free TUNE | Shared TUNE | Free HOLD | Shared HOLD | HOLD difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| 123460 | 0.661507 | 0.661130 | 0.620062 | 0.619799 | -0.000263 |
| 123461 | 0.664165 | 0.663916 | 0.621364 | 0.621398 | 0.000034 |
| 123462 | 0.662057 | 0.662023 | 0.620995 | 0.620876 | -0.000119 |

Shared mean ± sample SD: TUNE **0.662356 ± 0.001422**; HOLD **0.620691 ± 0.000815**. Reused free-map means: TUNE0.662576, HOLD0.620807. Paired shared-minus-free means are **−0.000220 TUNE** and **−0.000116 HOLD**. Across-seed SD of the paired differences:0.000174 TUNE and0.000148 HOLD.

The pointwise95% identity-bootstrap interval for the seed-averaged HOLD difference is[−0.000758,+0.000458]. This interval resamples identities, with seed variability reported separately. HOLD is a previously examined development benchmark.

The constraint gives close observed predictive performance with a slight TUNE reduction in all three seeds. It removes306,560 trainable gene-loading parameters (320,000 to13,440, a95.8% reduction of that map). This supports sharing the existing expression space as a plausible simplification. The experiment does not establish formal equivalence or a predictive improvement. The fixed basis remains in the model, and the parameter reduction is not a claim about checkpoint size or runtime savings.

The original optimizer, objective, source, common predictor initialization, calibration and all eight batch/hiding streams were matched per seed. All TUNE prediction replays had maximum error 0. Realized maps stayed in the fixed span (largest recorded absolute residual 1.49e-7). The shared input environment loaded once; worker time was 616.6 seconds, including 515.1 seconds in training timers. There were 336 retained new updates plus three discarded integration updates.

[Successful execution](https://github.com/pvd232/rico-rebuild/actions/runs/36903780771). Source:98ebb3126cf9709a38012af0e10f31f2ab0854d4. Artifact:11182689570, SHA256:f1cf69d2b3a01412dfa0010a80ba5628ba3766333642e2f3760b16f332c3af72. The full per-identity scores, sealed predictions, training records and logs are in that artifact. Numeric receipt:rank64_fixed_span_results.json.
