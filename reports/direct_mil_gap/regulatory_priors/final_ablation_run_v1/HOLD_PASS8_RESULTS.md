# Pass-eight HOLD diagnostic

All thirteen saved pass-eight checkpoints were evaluated at the user's explicit request on 1 October 2026. Seed 123460; 272 HOLD identities; 5,000 output genes; identity-mean Pearson Delta. No predictor updates, refitting, calibration changes or architecture selection occurred. HOLD is a previously used development benchmark.

| ID | Configuration | TUNE PD | HOLD PD | HOLD difference from A0 |
| --- | --- | ---: | ---: | ---: |
| A0 | Matched response-context control | 0.661331 | 0.618782 | +0.000000 |
| A1 | Correct direct programs, rank 128 | 0.660977 | 0.619398 | +0.000616 |
| A2 | Rewired direct programs, rank 128 | 0.658554 | 0.615281 | -0.003501 |
| A3 | Correct direct programs, rank 64 | 0.661507 | 0.620062 | +0.001280 |
| A4 | Correct direct programs, rank 256 | 0.660450 | 0.618700 | -0.000082 |
| A5 | Program map restricted to response span | 0.660900 | 0.619467 | +0.000685 |
| A6 | Correct propagated programs, depth 12 | 0.661193 | 0.619354 | +0.000572 |
| A7 | Rewired propagated programs, depth 12 | 0.658507 | 0.615334 | -0.003448 |
| A8 | Eight program fields | 0.661592 | 0.619706 | +0.000924 |
| A9 | Hierarchical process readout | 0.660370 | 0.619334 | +0.000551 |
| A10 | Gene conditioner with zero regulatory features | 0.661024 | 0.619502 | +0.000720 |
| A11 | Gene conditioner with correct AG/TF features | 0.661022 | 0.619500 | +0.000718 |
| A12 | Gene conditioner with shuffled AG/TF features | 0.661003 | 0.619481 | +0.000699 |

The rank-64 direct variant has the highest observed HOLD score, 0.620062, exceeding the matched context-only baseline by 0.001280. This is one seed at eight passes and does not designate a final winner.

The rank-128 direct reference adds 0.000616 over the matched baseline; its pointwise paired 95% interval is [-0.000872, +0.002114]. Correct assignments exceed rewired assignments by 0.004117, with interval [+0.002383, +0.005953]. Thus assignment specificity is clear in this comparison, while the reference model's improvement over baseline remains uncertain.

Relative to rank128, rank64 adds 0.000663 and rank256 loses 0.000699. Propagation changes HOLD by -0.000044. Eight decoder fields add 0.000308 over the rank128 reference and 0.000924 over baseline; their baseline-comparison interval narrowly includes zero. Correct AG/TF conditioning changes the score by -0.000002 relative to the same-capacity zero-feature control. Shared expression span and hierarchical grouping have small observed differences with intervals spanning zero.

## Paired comparisons

Pointwise 95% paired identity bootstrap intervals, 5,000 draws, seed20261001, without multiplicity correction. These describe the requested development diagnostic and do not supply an untouched-test evaluation.

| Comparison | HOLD difference | 95% paired interval |
| --- | ---: | --- |
| process_value | +0.000616 | [-0.000872, +0.002114] |
| membership_specificity | +0.004117 | [+0.002383, +0.005953] |
| rank64 | +0.000663 | [+0.000273, +0.001069] |
| rank256 | -0.000699 | [-0.001073, -0.000351] |
| shared_expression_span | +0.000069 | [-0.000679, +0.000817] |
| propagation | -0.000044 | [-0.000214, +0.000121] |
| propagation_specificity_increment | -0.000098 | [-0.000399, +0.000200] |
| eight_fields | +0.000308 | [-0.000355, +0.000974] |
| hierarchical_readout | -0.000065 | [-0.000945, +0.000817] |
| conditioner_capacity | +0.000104 | [-0.000009, +0.000228] |
| regulatory_evidence | -0.000002 | [-0.000086, +0.000080] |
| regulatory_assignments | +0.000018 | [-0.000042, +0.000081] |
| eight_fields_vs_baseline | +0.000924 | [-0.000018, +0.001885] |

## Verification and execution

The GPU environment loaded once. All thirteen TUNE prediction arrays replayed exactly, with maximum absolute error zero. All model state hashes and checkpoint file hashes were unchanged. All HOLD predictions were sealed before the separate scoring process opened the pinned HOLD truth. CPU Pearson Delta scoring also reproduced the stored TUNE identity scores within the existing tolerance.

Inference took 57.71 seconds and scoring 3.27 seconds, excluding process startup. GitHub prediction/scoring steps together took 73 seconds. The original HOLD file guard remained active during prediction generation; the separate scoring process records the user's explicit authorization.

Execution run: https://github.com/pvd232/rico-rebuild/actions/runs/36840163120

Execution revision: 6cfba778aa78c56c24e00ea8c217a8205d0c0111.

HOLD truth SHA256: 45a35f2e375f70edfa5ad166598de58ff0d37c54e859f91cdc36174bf4e33fe8.

Artifact 11151446349: SHA256 04f8eed43f199af4849cc060ef5a3d5a71838b5a5661b8fb4c6cfa9c9363c8fd. It contains all prediction arrays, per-identity scores, the sealed manifest, checkpoint hashes, logs and numeric results. The repository copy of the numeric receipt is hold_pass8_results.json.

The earlier pass-eight report records the state before this requested HOLD diagnostic. This report and HOLD_ACCESS_AMENDMENT.md record the outcome access that followed. Training, confirmation and the final raw-input rebuild remain paused.
