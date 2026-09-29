# GenePT replacement at a fixed student endpoint

Fresh measured-FIT teacher/student training; teacher15 frozen for student training; student32 is the primary endpoint. Every alternative removes the original graph GenePT module. The no-text control measures whether the original path itself contributes. All common parameters and initial predictions are matched.

| Sole text path | Mean HOLD | Change vs original | Change vs no text | Mean TUNE | HOLD wins vs original | Worst HOLD |
|---|---:|---:|---:|---:|---:|---:|
| Original graph GenePT | 0.579263033 | +0.000000000 | +0.000859074 | 0.349140678 | 0/4 | 0.578960131 |
| No GenePT | 0.578403959 | -0.000859074 | +0.000000000 | 0.349387499 | 0/4 | 0.578008708 |
| Student concatenation | 0.579185152 | -0.000077881 | +0.000781193 | 0.349534517 | 2/4 | 0.578544145 |
| Student FiLM | 0.579473992 | +0.000210959 | +0.001070033 | 0.350076474 | 2/4 | 0.578902245 |
| Shared metric text map | 0.578679546 | -0.000583488 | +0.000275587 | 0.349968622 | 0/4 | 0.578344580 |

| Text path | Teacher | Student | HOLD | Change vs original | Change vs no text | TUNE |
|---|---:|---:|---:|---:|---:|---:|
| reference | 123460 | 123460 | 0.579472950 | +0.000000000 | +0.000849958 | 0.348920602 |
| reference | 123460 | 123461 | 0.579555326 | +0.000000000 | +0.000762455 | 0.350082984 |
| reference | 123461 | 123460 | 0.579063726 | +0.000000000 | +0.000872462 | 0.347799010 |
| reference | 123461 | 123461 | 0.578960131 | +0.000000000 | +0.000951423 | 0.349760114 |
| no_text | 123460 | 123460 | 0.578622992 | -0.000849958 | +0.000000000 | 0.349051952 |
| no_text | 123460 | 123461 | 0.578792872 | -0.000762455 | +0.000000000 | 0.350195336 |
| no_text | 123461 | 123460 | 0.578191264 | -0.000872462 | +0.000000000 | 0.348226991 |
| no_text | 123461 | 123461 | 0.578008708 | -0.000951423 | +0.000000000 | 0.350075717 |
| concat | 123460 | 123460 | 0.579485802 | +0.000012852 | +0.000862810 | 0.349308206 |
| concat | 123460 | 123461 | 0.579456573 | -0.000098754 | +0.000663701 | 0.350449657 |
| concat | 123461 | 123460 | 0.579254089 | +0.000190363 | +0.001062825 | 0.348278607 |
| concat | 123461 | 123461 | 0.578544145 | -0.000415986 | +0.000535437 | 0.350101598 |
| film | 123460 | 123460 | 0.578902245 | -0.000570705 | +0.000279253 | 0.349495757 |
| film | 123460 | 123461 | 0.580288860 | +0.000733533 | +0.001495988 | 0.351209405 |
| film | 123461 | 123460 | 0.579014474 | -0.000049252 | +0.000823210 | 0.348424755 |
| film | 123461 | 123461 | 0.579690390 | +0.000730259 | +0.001681682 | 0.351175978 |
| scorer | 123460 | 123460 | 0.578816956 | -0.000655994 | +0.000193964 | 0.349665437 |
| scorer | 123460 | 123461 | 0.579120669 | -0.000434658 | +0.000327797 | 0.350771222 |
| scorer | 123461 | 123460 | 0.578435978 | -0.000627748 | +0.000244714 | 0.348860107 |
| scorer | 123461 | 123461 | 0.578344580 | -0.000615551 | +0.000335872 | 0.350577723 |

## Interpretation

Removing the original GenePT path changes mean HOLD by -0.000859074 and wins 0/4 matched pairs.

Student concatenation improves on the no-text control in 4/4 pairs (mean +0.000781193); versus the original graph path it wins 2/4 (mean -0.000077881).

Student FiLM improves on the no-text control in 4/4 pairs (mean +0.001070033); versus the original graph path it wins 2/4 (mean +0.000210959).

Shared metric text map improves on the no-text control in 4/4 pairs (mean +0.000275587); versus the original graph path it wins 0/4 (mean -0.000583488).

FiLM student seed 123460: HOLD changes versus the original across the two teachers are -0.000570705, -0.000049252.

FiLM student seed 123461: HOLD changes versus the original across the two teachers are +0.000733533, +0.000730259.

No replacement passed the predeclared confirmation gate. Retain the frozen original graph GenePT recipe.

## Learning diagnostics

Full-FIT losses at initialization and epoch32, averaged over matched trajectories. Alignment is cosine loss at weight1; reconstruction is weighted by0.1. Gradient norms are computed separately for each objective on a fixed masked FIT128 probe; they are not parameter-update magnitudes.

| Path | Epoch | Alignment | Weighted reconstruction | Text norm | Text response gradient | Text alignment gradient | Text reconstruction gradient |
|---|---:|---:|---:|---:|---:|---:|---:|
| reference | 0 | 0.9966514 | 0.09401829 | 0 | 0 | 0 | 0 |
| reference | 32 | 0.2035621 | 0.0894487 | 1.59647 | 0.004076783 | 0.02379396 | 0.0001227771 |
| no_text | 0 | 0.9966514 | 0.09401829 | 0 | 0 | 0 | 0 |
| no_text | 32 | 0.2065005 | 0.08949029 | 0 | 0 | 0 | 0 |
| concat | 0 | 0.9966514 | 0.09401829 | 0 | 0.005309444 | 0.07678911 | 0.0003048275 |
| concat | 32 | 0.1881257 | 0.08918609 | 2.5568 | 0.008605519 | 0.05993615 | 0.0003998008 |
| film | 0 | 0.9966514 | 0.09401829 | 0 | 0.02266268 | 0.2303647 | 0.001196856 |
| film | 32 | 0.1788751 | 0.0888251 | 3.183743 | 0.01049073 | 0.1047358 | 0.001079813 |
| scorer | 0 | 0.9966514 | 0.09401829 | 0 | 0.1125058 | 0 | 0 |
| scorer | 32 | 0.2064853 | 0.08948965 | 0.0956461 | 0.0366202 | 0 | 0 |

The scorer text map receives retrieval and its own regularization gradients. Alignment and the analytic reconstruction readout operate on the student query before this map, so their text-map gradients are zero by construction. The teacher receives no student-stage gradients in any arm.

Epoch16 diagnostic HOLD means: reference=0.578809230, no_text=0.578011993, concat=0.579091247, film=0.579462596, scorer=0.578279919. No epoch was selected retrospectively.

Predeclared confirmation gate: four-pair mean HOLD gain >=0.0002, at least3/4 wins, and worst HOLD no more than0.0001 below the reference worst. Qualifying variants: none.

Executed source `ff03f34f5cbc12454ef54b702d24ee6a6c266769`. [GitHub run](https://github.com/pvd232/rico-rebuild/actions/runs/36501570799). Cloud revision `86cfda682ae8c03629d8ff82bf1829c559297f6b832c9f2659113a1d43fb7e46`. All 60 checkpoints replayed in a fresh process; maximum error 0.0. All 340 cloud files hash verified.

- [Exact model receipts](genept_replacement_20260928/receipt.json), [paired endpoints](genept_replacement_20260928/paired_primary_endpoints.csv), [all endpoints](genept_replacement_20260928/all_endpoints.csv).
- [Every-epoch loss and gradient traces](genept_replacement_20260928/student_loss_and_gradient_trajectories.csv), [teacher traces](genept_replacement_20260928/teacher_loss_trajectories.csv), [decision](genept_replacement_20260928/decision.json).
- [Protocol](direct_mil_genept_replacement_protocol_2026-09-28.md), [implementation review](direct_mil_genept_replacement_review_2026-09-28.md).

Placement changes necessarily change parameter count and gradient routes. The text scorer also receives a separate0.1 Frobenius penalty at the metric learning rate. These are matched recipe comparisons, not parameter-count-matched causal tests of placement alone. HOLD is adaptive development data; repeated seeds do not create an independent test population. No ensembles, previous-predictor targets, best-seed selection or frozen-pointer changes.
