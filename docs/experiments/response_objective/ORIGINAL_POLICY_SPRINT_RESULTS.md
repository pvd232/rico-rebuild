# Original-split frozen Hopfield policy sprint — results

The TUNE-selected common readout reaches mean test PD 0.570243903199 on the original split.
Only the inference policy changes: temperature 0.0575 and top-k 1200. Gene-shift scale is 1.0.
All three saved encoders, split-specific data, saved transforms and loss weights are reused.

| Procedure | Mean TUNE PD | Mean test PD |
|---|---:|---:|
| Frozen parent | 0.339678214204 | 0.569913022833 |
| TUNE-selected common policy | 0.339725744443 | 0.570243903199 |

| Seed | Parent test PD | Selected test PD | Change |
|---|---:|---:|---:|
| 123457 | 0.569783741470 | 0.570412246591 | +0.000628505121 |
| 123458 | 0.570504736071 | 0.570674185195 | +0.000169449125 |
| 123459 | 0.569450590957 | 0.569645277810 | +0.000194686853 |

This is a small mean improvement of 0.000330880366. Two individual seeds exceed 0.57; the third
scores 0.569645277810. The mean target is met without selecting the best test seed.

The registered grid contained 42 temperature/top-k pairs plus the original per-seed-policy control.
Both single-model and equal-weight-ensemble selections were frozen from TUNE before new test scoring.
The separately TUNE-selected ensemble uses temperature 0.0575, top-k 600: TUNE 0.341224180828,
test 0.571905192427. This ensemble metric is distinct from mean seed performance.
The unchanged-policy ensemble scores test 0.571942644410; it was not promoted using test results.

Original and expanded frozen baselines were authenticated and replayed separately on local MPS.
Maximum test-PD drift from the original L4 receipt: 7.05e-09.
The selected prediction matrices reproduced exactly in a fresh MPS process (18 matrices across all reported policies).
The assay remains RICO CP10K/log1p/global-control Pearson delta. Historical test exposure remains
part of the development record; this is not a new untouched external benchmark.

Code: 08f09fa9042741ee918c518315b9586f7cf70126
Candidate receipt: configs/frozen_hopfield_original_readout_2026-09-28.json
Receipt SHA256: e94c9814e07680fff7c197f280f9c50a0984ca6a4f3d2934c07610d1bf928d6f
Experiment snapshot: edf96a1c5ba9018e12051e8be5a16baa1a9b54c62b63e341adc265bd3f9601b4
Model parent snapshot: 40091d20314be7cbaaadb1c76be7877060b780af7d19d1c988ec81ef3af43ea7
