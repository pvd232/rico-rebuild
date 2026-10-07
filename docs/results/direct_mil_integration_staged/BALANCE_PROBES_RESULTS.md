# Full176 learned balance: normalization recovers most of the lost HOLD score

The selected fresh student achieves **TUNE 0.366626606, HOLD 0.590142128**.
It improves HOLD by **+0.004232754** over the retained ungated304
model and remains **-0.000618120** below the old176-to64 projected baseline.
All176 biological coordinates remain available. A single positive Family/interaction
amplitude ratio is learned from FIT; it is not a manually selected score weight.
The ratio is **8.0715** in the fresh model, followed by biological L2 normalization.
The candidate is retained separately; no production pointer was changed.

## Matched screen and selected fresh student

The four scorer arms share the same frozen core, cached coherent20% donor-withholding
episodes, initial W/temperature and reset Adam state. Their predictions at initialization
are tensor-identical. Each trains16 epochs. TUNE selected C before the one fresh16-epoch
student retrain and before HOLD scoring. The fresh run uses the same initialization,
seed and streams as the original full304 student, with the C scorer formulation.

| Phase / arm | TUNE PD | HOLD PD | Learned Family / interaction amplitude ratio |
|---|---:|---:|---:|
| screen / A_control | 0.365240356 | 0.585624611 | 1.000 |
| screen / B_balance_post | 0.365987392 | 0.587556868 | 3.074 |
| screen / C_balance_pre | 0.366116465 | 0.589980630 | 9.803 |
| screen / D_weak_gram | 0.364536790 | 0.584143806 | 1.000 |
| joint / C_balance_pre | 0.366626606 | 0.590142128 | 8.071 |
| Previous ungated304, fresh16 | 0.365460056 | 0.585909374 | 1.000 |
| Frozen192 with H176-to64 | 0.366632033 | 0.590760248 | Not this parameterization |

A is the current scorer continued with a frozen student. B learns block scaling after
normalizing biology; C applies the same scaling before normalizing biology. D only
reduces the Gram coefficient from0.1 to0.01. B and C use the same scalar learning rate.
No teacher training, response-gain calibration, feature addition or upstream rebuild occurred.

## What the comparisons support

* B minus A: **+0.001932256 HOLD**, +0.000747037 TUNE. Making relative biological
  weighting easier to learn outside the W penalty helps this matched comparison.
  Since W already represents the same linear transformation, this does not establish
  that more linear capacity was needed.
* C minus B: **+0.002423762 HOLD**, +0.000129073 TUNE. The comparison supports
  biological normalization after learned scaling as useful in this setting.
* D minus A: **-0.001480805 HOLD**, -0.000703565 TUNE. D has the lowest FIT retrieval
  loss but the worst screen TUNE/HOLD. Simply weakening the whole metric penalty did
  not address the generalization problem.
* The fresh C student confirms recovery at0.590142 HOLD. Its difference from the
  warm screen C is not a clean estimate of student coadaptation: initialization,
  optimizer history and total training differ between those phases.

This is one seed and an adaptive development experiment. The result supports a useful
weighting/normalization mechanism; it does not establish an optimal ratio, prove that
interaction biology is intrinsically less useful, or validate a general SOTA claim.
C's ratio is still increasing at epoch16, so this fixed-budget run does not establish
convergence. No additional sweep or training was launched.

## Relative gradients and norms

![Gradient and scaling traces](../../../archive/reports/direct_mil_integration_staged/balance_gradients.svg)

The following are weighted retrieval gradients on the fixed FIT128 probe at the end
of the fresh C run. The parameter-relative quantity is gradient L2 norm divided by
parameter L2 norm in the corresponding columns of W. Input RMS measures gradients
with respect to the scorer inputs. Component energies are before final normalization;
cross terms are logged separately, so these are not additive variance fractions.

| Block | W gradient RMS | W gradient / parameter norm | Input gradient RMS | Mean squared component norm |
|---|---:|---:|---:|---:|
| family | 3.566e-05 | 6.221e-04 | 1.137e-05 | 0.89423 |
| interaction | 8.234e-06 | 1.440e-04 | 2.413e-07 | 0.08435 |
| response | 3.048e-05 | 5.335e-04 | 3.249e-05 | 1.01034 |

Interaction gradients remain nonzero, but learned scaling substantially reduces their
magnitude and influence. This is different from a disconnected gradient path.
Fresh C has W condition number2.434 and W-times-scaling linear-factor condition9.521;
the latter does not capture C's additional per-row normalization. Gram/retrieval
matrix-gradient norm ratio is36.82%, with cosine-0.389. No arm clips any step. The
largest joint preclip gradient norm is0.641 versus the clipping threshold5.

Relative norms for every trainable group, individual loss terms, signed scale gradients,
actual first-step optimizer updates, singular diagnostics, component cross terms,
donor concentration and block-permutation sensitivities are retained for epoch0-16.
Undefined parameter-relative norms at a zero initial log-ratio are recorded as null,
not replaced with an artificial finite value.

## Response magnitude and biological-family error profiles

![HOLD error profiles](../../../archive/reports/direct_mil_integration_staged/balance_errors.svg)

[Per-perturbation HOLD CSV](../../../archive/reports/direct_mil_integration_staged/balance_selected_hold_errors.csv) includes PearsonDelta,
RMSE, relative RMSE, predicted and observed response RMS, amplitude ratio, target-direction
gain and paired differences against all three comparators. All FIT/TUNE/HOLD CSVs and
complete subgroup summaries are in the [error-profile archive](../../../archive/reports/direct_mil_integration_staged/runs/36550500694/error_profiles.zip).

Magnitude bands use observed gene-delta RMS with boundaries learned from FIT only.
The HOLD population is concentrated in stronger-response bands, so these are not
HOLD quintiles with equal sample sizes. Relative RMSE divides RMSE by observed RMS.

| FIT-defined response band | HOLD perturbations | Fresh C PD | Relative RMSE | PD change vs ungated304 |
|---|---:|---:|---:|---:|
| Q1 | 11 | 0.29168 | 1.02247 | -0.01060 |
| Q2 | 32 | 0.46299 | 0.92341 | +0.00139 |
| Q3 | 51 | 0.50237 | 0.86459 | +0.00583 |
| Q4 | 84 | 0.57456 | 0.80202 | -0.00109 |
| Q5 | 95 | 0.72842 | 0.70297 | +0.01076 |

Weak responses have poorer correlations and higher relative errors. Within HOLD,
observed magnitude versus PD has Spearman rho0.489, while versus relative RMSE it is
-0.437. Absolute RMSE grows with response magnitude, so raw RMSE alone would obscure
this pattern. The patch's PD changes are not monotonically related to magnitude
(rho0.010). The mean predicted/observed RMS ratio is0.503, median0.476. This amplitude
shortfall does not imply that multiplying all predictions by a constant would improve
PearsonDelta; that correlation is invariant to positive whole-vector scaling.

Named biological groups use the pinned HGNC gene-group source. All2057 perturbations
resolve to HGNC;1787 have at least one group membership. Family64 neighborhoods are
separate FIT-only spherical clusters and are not labeled as named biological families.
Below are all HGNC groups with at least10 HOLD perturbations. Memberships overlap;
intervals are descriptive paired normal95 intervals with no multiple-testing adjustment.

| HGNC group | n | Fresh C PD | Change vs ungated304 | Descriptive95 interval |
|---|---:|---:|---:|---|
| Armadillo like helical domain containing | 13 | 0.64925 | +0.00181 | [-0.01146, +0.01508] |
| Large subunit mitochondrial ribosomal proteins | 10 | 0.67566 | +0.00047 | [+0.00012, +0.00082] |
| MicroRNA protein coding host genes | 21 | 0.50489 | +0.03285 | [-0.01198, +0.07769] |
| Mitochondrial ribosomal proteins | 16 | 0.66038 | +0.00082 | [-0.00023, +0.00187] |
| RNA binding motif containing | 19 | 0.48050 | +0.00591 | [-0.02763, +0.03945] |
| RNA polymerase subunits | 11 | 0.71235 | +0.00019 | [-0.01192, +0.01230] |
| Small nucleolar RNA protein coding host genes | 13 | 0.59216 | -0.01088 | [-0.02009, -0.00166] |

The apparent microRNA-host gain is heterogeneous, not evidence of uniform improvement
in that biological group. Small-nucleolar-RNA host genes lose0.01088 PD versus ungated304,
although they remain0.01003 above the older projected baseline. Comparator choice matters.

## Recovery is concentrated in a few large corrections

Of273 HOLD perturbations,152 improve and121 worsen versus ungated304. The median PD
change is only+0.000283, compared with the mean+0.004233. The five largest improvements
contribute+0.004870 to aggregate PD; the remaining268 contribute-0.000638 in aggregate
(their own mean change is-0.000650). These are descriptive post-selection diagnostics,
not a filtered benchmark or a proposal to discard any perturbation.

| Perturbation | PD change vs ungated304 | PD change vs frozen192 |
|---|---:|---:|
| RPS19BP1 | +0.48977 | -0.00381 |
| HBS1L | +0.38832 | +0.00126 |
| ZCRB1 | +0.29796 | -0.03442 |
| CXXC1 | +0.08372 | +0.02233 |
| SNAPC1 | +0.06984 | -0.02201 |

RPS19BP1, HBS1L and ZCRB1 are especially large corrections. The old projected model
already handled these substantially better than ungated304. Much of this patch is
recovering those failures, rather than establishing a broad new biological advantage.
The full CSV and archive preserve regressions as well as improvements.

## Reproducibility and retained candidate

* [Protocol](BALANCE_PROBES_PROTOCOL.md); numerical source
  `e15640a8c629bb81609fbbe194c0b76f21c80b8f`.
* [L4 run36550500694](https://github.com/pvd232/rico-rebuild/actions/runs/36550500694): success.
  Four frozen-core scorers plus exactly one fresh student; no teacher refit.
* [Candidate receipt](../../../archive/configs/frozen_direct_mil_balanced304_candidate_2026-09-29.json)
  pins the fresh C model, input frame, teacher keys, learned ratio and all prediction hashes.
* [Verification](../../../archive/reports/direct_mil_integration_staged/runs/36550500694/runner_verification.json): all five checkpoints replay
  with maximum prediction error0; screen cores and input hashes remain exact.
  Preflight also checks scale finite differences, analytical Gram derivatives,
  hidden-donor mutation invariance and optimizer coverage.
* Viper snapshot `dc20f11face6e9e7651dbe0602e401e495cc6bd5e7b99089ae206fe370dc4eeb`:
 92 files,245061772 bytes; all cloud files verified. Prefix
 `experiments/direct_mil_press_graph/36550500694/`.
* [Raw run receipts](../../../archive/reports/direct_mil_integration_staged/runs/36550500694), [plot data](../../../archive/reports/direct_mil_integration_staged/balance_diagnostic_data.json)
  and `tools/plot_balance_diagnostics.py` reproduce these diagnostics without training.

HOLD remains a development endpoint: prior HOLD outcomes informed this hypothesis.
Selection for this run was frozen on TUNE before its HOLD scoring. Neither the old
frozen baseline nor a serving pointer was overwritten.
