# Integration coverage audit against the original dependency plan

The target remains canonical HOLD0.595, not merely a stable merged model.
Frozen C16 canonical HOLD0.590142128 is0.004857872 below target. Three student
seeds with the same teacher average0.591080484,0.003919516 below target. The best
observed seed0.592369694 is still0.002630306 below target and is not selected.
Presence of the major components does not establish the originally proposed
individual effects or additive gains. The earlier completion claim was too broad.

| Planned step | Actual evidence / gap |
|---|---|
| Keep A populations, axes, response frame, control ridge and normalization | Implemented and hash/replay verified. Fully aligned teacher64 inputs retained; raw210/all-cell probes were separate completed experiments. |
| Preserve interaction112 in teacher's additive biological pathway | Preserved: original176 query weights copied; Control64 columns zero initialized. |
| Control64, then FiLM, then constant anchor, then fading anchor separately | NOT isolated in this merge. Full transfer combined all of these and initially used15 teacher epochs. |
| Family64+Control64 FiLM, with interaction112 retained additively | Actual multiplicative gamma receives full176+Control64 (240D), not the proposed Family64+Control64-only128D. Additive pathway retains all176+Control64. Zero-gamma initial teacher parity was verified. This is an explicit architectural deviation. |
| Keep teacher25; test15 separately | Initially changed to15 inside the package. Later15/25 was directly crossed with three biological-head rates, and25 selected for the retained candidate. Does not retroactively isolate the initial teacher changes. |
| Anchor in teacher's existing response frame | FIT-standardized aligned210 response SVD128 anchor; no archived response frame substituted. Constant-versus-fading not isolated on A. |
| Separate graph and GenePT | Completed on original aligned base: HOLD baseline0.589589618, graph0.587441017, graph+GenePT0.588619834. GenePT helped relative to graph alone; combined addition was negative in that context. |
| Matched A / A+T / A+G / A+T+G factorial | NOT previously completed. Old baseline/graph and later package graph-off/on changed scorer/regularizers/schedule/teacher duration between pairs. Subtracting those pairs does not identify a teacher-graph interaction. |
| Shared scorer with exact original5cos(response)+4cos(biology) initialization | NOT implemented as proposed. Transferred192 scorer used equal normalized blocks andT0.115, giving approximately4.347826 times each cosine at identity W. Graph-on/off initial parity is not parity with A's logits. |
| Remove heuristic family score while retaining biology | Achieved by learned C304 with all176 inputs and learned pre-normalization block ratio. H176-to64 and its anchor were subsequently removed by user instruction. Do not restore them silently to replay an obsolete initialization experiment. |
| Withholding and VarPro as separate matched factors | Mechanisms present and tested for mask invariance/exact auxiliary gradients, but their isolated gains on the merged model remain unmeasured. |
| Student16/32, schedule and metric LR |16/32 and rates were tested on the previous scorer; C now has exact-state16-to32 continuation. C32 lost TUNE and did not improve HOLD. Schedule alone is not isolated. C matrix0.3x reflects completed rate probes, not blindly imported0.03x. |
| Calibrate after architecture, FIT fit/TUNE selection | Final C calibration declared as15 gain/ridge combinations; separate recipe from architectural tests. |
| Package exact inference assets | Standalone pinned-catalog inference export and fresh-process replay; upstream cached features/control outputs remain fixed. Arbitrary-gene serving is not validated. |

## Bounded missing interaction test

Run three additional canonical student16 fits, reusing frozen C16 for the fourth
arm. Across all four, fix the CURRENT learned C304 scorer, same fresh student
initialization,20% withholding, VarPro, LR schedule, loss weights, gain1 and
shift10000. Toggle only original aligned teacher25 versus merged teacher25,
and spectral-G+GenePT off versus on. Verify graph-on/off fresh parity and exact
replay of the reused both arm. Freeze TUNE ranking before new HOLD results.

Compute interaction=PD(both)-PD(teacher_only)-PD(graph_only)+PD(A_context), and
report conditional teacher and graph effects. A_context denotes the original
teacher/no graph under the CURRENT common student recipe. This cleanly tests
interaction in the present learned stack, not the originally proposed A recipe.
It does not isolate Control64/FiLM/anchor individually. One matched seed; no
teacher refit, ensemble, automatic baseline promotion or broad hyperparameter
sweep. Preserve per-perturbation magnitude/family diagnostics and every result.

## Completed followup status

The bounded current-recipe2x2 is complete: HOLD interaction+0.000283291,
with TUNE favoring teacher-only and HOLD favoring both. See
[BALANCED_FACTORIAL_RESULTS.md](BALANCED_FACTORIAL_RESULTS.md). This closes the
interaction question for one seed under C304, while preserving the distinct
unmeasured original-A recipe and individual teacher factors above.

Continuation/seed validation and final calibration are complete. Both frozen
and calibrated catalog bundles replay exactly. See
[BALANCED_FINISH_RESULTS.md](BALANCED_FINISH_RESULTS.md). The frozen canonical
HOLD remains0.590142128 and three-student mean0.591080484;0.595 is unmet.

## Restricted FiLM followup

The originally proposed Family64+Control64-only multiplicative boundary was
tested in run36556922999 while retaining additive interaction112. HOLD rises
0.590142128→0.590306112, TUNE falls0.366626606→0.366165114. The declared user
HOLD tie-break applies within0.00001 TUNE; this larger gap retains the existing
baseline. The higher-HOLD candidate and all gradients/errors are saved. See
[FILM_BOUNDARY_RESULTS.md](FILM_BOUNDARY_RESULTS.md). This closes that boundary
comparison for one seed; individual Control64/no-FiLM and anchor factors remain
unisolated. The0.595 target remains unmet.
