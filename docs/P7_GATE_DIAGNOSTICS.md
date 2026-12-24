# P7 gate audit

The final P7 process heads are independently normalized, rank-32 fields with separate role parameters. The gate network is LayerNorm(128), Linear(128,32), SiLU, Linear(32,6), sigmoid. The last-layer weight is initialized to zero and its bias to log(9), so each initial gate is 0.9. The original field calibration also multiplies by 0.9. See the exact historical driver `experiments/p7_checkin/source/seven.py` and the P74–P76 checked-in evidence.

## Observations

Across 948 supported field/query/seed entries (three seeds, 82 TUNE queries), mean gate was 0.9986355, SD 0.0038807; 97.1519% exceeded 0.99. Mean sigmoid derivative was 0.00134766, versus 0.09 initially (66.8 times smaller). Replacing all adaptive gates with their supported field means changed mean TUNE by -3.59e-9. The model's conditional gates did not discriminate useful versus unhelpful field contributions.

| Field | Mean full minus field-zeroed TUNE | Correlation of gate with field benefit |
|---|---:|---:|
| Reactome | 0.00007129 | -0.031 |
| CORUM | 0.00007220 | -0.060 |
| MitoPath | 0.00008333 | 0.099 |
| Functional | 0.00011913 | 0.038 |
| Machinery | 0.00000813 | 0.181 |
| RNA | 0.00000217 | 0.014 |

These are one-at-a-time inference interventions, not additive effects or retrained models. Data bytes checked against P74/P75/P76 ExternalRun records at 01MAJRN14521DM3DV5F9ZG2WPV, 01MAJRN48MM2070BTX5T1TVPM5, and 01MAJRN6TF3P5KJDR7FPH29RWR. P7 scores independently rescored at 01MAJRSW9RAXRDWQAKNXQP1JKX.

## Increased influence

The recorded three-seed sweep (`experiments/p7_influence/scores.csv`) changes initial target **and** activity RMS cap relative to original P7. Within the sweep:

| Initial target | TUNE | HOLD | Supported gates >0.99 | Adaptive minus constant TUNE |
|---|---:|---:|---:|---:|
| 5% | 0.67043849 | 0.63025582 | 98.10% | -0.000006269 |
| 10% | 0.67086773 | 0.63023065 | 97.47% | -0.000006437 |
| 20% | 0.67093621 | 0.63034377 | 97.78% | -0.000005925 |

All are below the original P7 mean TUNE / HOLD 0.67442486 / 0.63373488. The increased-influence sweep does not isolate initialization strength from the changed cap. It does show saturation persists even under greater initial field influence.

## Gradient diagnosis and proposed controlled test

The mechanism AdamW optimizer owns all activity parameters including gates; the optimizer coverage checks reject unassigned parameters. The zero last-layer weight blocks upstream gate-network gradients at initialization until that weight moves. The gate only receives the final gene-correlation loss, not a separate selection target. Existing optimization traces report hashes and aggregate parameter blocks, not independent gate-gradient norms; actual gradient values cannot be recovered from the hashes. The decoder separately normalizes and constrains field gains with a shared L1 budget.

The one-sided ceiling and saturated sigmoid derivative plausibly explain the gate's inability to selectively modulate fields, but a controlled intervention is needed. Compare frozen g=1 to learnable g=2 sigmoid(z), initialized at z=0, with identical calibrated initial effective contribution and original decoder cap. Log gate-specific gradient norms and logits, support and per-query field-zero/fixed delta, final strength and process-vs-zero RMS. Select using TUNE or a genuinely independent FIT fold; keep HOLD sealed until selection freezes. If this fails, investigate whether a FIT-only cross-fitting objective for field benefit improves the conditional gate. Do not claim this alternative was tested.
