# State matching and response geometry

All 18 new matched fits and six new geometry diagnostics completed as native VIPER records; nine previously verified controls were reused. See [the approved experiment plan](PLAN.md).

The outer evaluation uses only the three frozen FIT folds, not the original TUNE or HOLD. The mean-only teacher, architecture, selection rules, target expression, gene panel, and independent priors were held fixed. There are three seeds per fold and arm.

Native aggregate: `01MARPZH7AK1WF1TRVKPRV0WC4`. Citation-backed SVG/PDF/PNG diagnostic: `01MARQ2ABV4G5NC0NFD65JXA8G`.

## Results

| Residuals / basis | Inner Pearson-Δ | Outer Pearson-Δ | Published cohort outer | Additional cohort outer |
|---|---:|---:|---:|---:|
| State-matched residuals / OT basis | 0.371733 | 0.366764 | 0.606058 | 0.185937 |
| Global residuals / same OT basis | 0.373053 | 0.367373 | 0.605291 | 0.187585 |
| Global residuals / global FIT basis | 0.374217 | 0.367947 | 0.604317 | 0.189330 |

Positive differences favor state matching or its derived basis. Intervals resample the 1,703 outer-FIT queries, conditional on the fixed folds and seeds.

| Paired contrast | Δ Pearson-Δ | 95% interval | Published | Additional |
|---|---:|---|---:|---:|
| Residual effect A−B | -0.000609 | [-0.001700, +0.000502] | +0.000767 | -0.001648 |
| Basis effect B−C | -0.000575 | [-0.001229, +0.000084] | +0.000974 | -0.001745 |
| Total effect A−C | -0.001184 | [-0.002487, +0.000122] | +0.001741 | -0.003393 |

## Native metric identities

All plotted values were resolved from the native catalog; identical binary64 values are listed below. The full receipts and per-query data remain in the project’s native artifact store.

| Metric | Value |
|---|---:|
| `state_ot` | 0.36676393223460341 |
| `state_global_fixed` | 0.36737267361812959 |
| `state_global_refit` | 0.36794745790598493 |
| `state_residual_gain` | -0.00060874138352611624 |
| `state_basis_gain` | -0.00057478428785539117 |
| `state_total_gain` | -0.0011835256713815072 |
| `state_residual_low` | -0.0017001186635134777 |
| `state_residual_high` | 0.00050150602560856006 |
| `state_basis_low` | -0.0012293372818983953 |
| `state_basis_high` | 8.3753290865883729e-05 |
| `state_total_low` | -0.0024867076689050562 |
| `state_total_high` | 0.00012232071572207889 |

The figure was rendered by the native diagnostic from these resolved citations. Its SVG SHA-256 is `6e0eb6fdfb93ab93e5f08a712e7aa16a1e087618183661230f17a5a626f7342f`.

## Reproducibility

Code lives in `src/rico/domain/global_response.py`, `src/rico/experiments/state_matching.py`, `state_matching_summary.py`, and `state_matching_figure.py`. The aggregate checks exact A/B basis identity, B/C residual identity, matched source identity, terminal uniqueness, and evaluation-axis consistency.
