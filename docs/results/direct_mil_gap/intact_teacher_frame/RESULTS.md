# Teacher response-frame alignment on the locked intact-interaction GO stack

One matched intervention, no sweep: retain the same shared176 biological identity, sampled FIT cells and masks,64-D teacher input, losses, teacher25/student16, scorerT0.2/family4, donor values, output decoder, controls, ctrl19 and gene shift. Substitute the rebuilt response projection and normalization statistics, and train the teacher against rebuilt210-D coefficients, rebuilt decoder and restored matched-response targets. Retrain three student seeds against this one new teacher.

The archived new_bags were made from exactly the same archived cell residuals and cell IDs as old_bags. They were not reconstructed by inverting the lossy64-D old representation. Their projection and normalization were checked against the current rebuilt FIT coefficient matrix and decoder. The old197151-cell FIT source pool remains; this is not a teacher cell-population restoration. The64-D input bottleneck remains.

The teacher projection formula itself is unchanged: D(DᵀD+0.001I)⁻¹ followed by top64 uncentered FIT coefficient SVD directions. Its new FIT perturbation-level mean/std are used, with floor1e-6. Teacher210-D target standardization likewise uses rebuilt FIT moments. The donor encoding retains its existing gene-centering convention; this experiment aligns the basis/targets and preserves each producer's established formula, rather than claiming every preprocessing operation is identical.

## Paired epoch16 results

| Seed | Frozen TUNE | Aligned TUNE | Frozen HOLD | Aligned HOLD | HOLD change |
|---|---:|---:|---:|---:|---:|
| 123460 | 0.367272210 | 0.366324696 | 0.590928870 | 0.589806877 | -0.001121993 |
| 123461 | 0.366929288 | 0.366930565 | 0.590948588 | 0.591041951 | +0.000093363 |
| 123462 | 0.364134937 | 0.363404291 | 0.588098608 | 0.586516057 | -0.001582551 |

Mean frozen HOLD **0.589992022**; mean aligned HOLD **0.589121629**; change **-0.000870394**. Mean TUNE change **-0.000558961**. Step02 and Step03 HOLD coincide; no calibration was added.

All three frozen candidates replayed exactly before training. All new teacher keys and all FIT/TUNE/HOLD predictions replayed exactly in a fresh process, max error0.0. FIT-only fitting, no FIT+TUNE refit; HOLD-guided development evaluation is explicitly authorized and not an independent test. Original frozen receipt remains unchanged. Raw receipts retain all loss histories and coefficient/identity/retrieval diagnostics.

Actions [36525448477](https://github.com/pvd232/rico-rebuild/actions/runs/36525448477); executed source `3c131be9954606acb903c168013d25d42cbf9d60`; Viper `7fd76ccf17d2cf0c1f8364490ceedbacb7e6db6101ffa38be5c3fa6ea79305e6`; 78 verified files / 776353085 bytes.
