# Fresh response-supervised Direct-MIL: verified handoff

Best fresh result: **HOLD 0.5796925422005266; TUNE 0.3482709744310938**. This falls short of 0.58 by 0.0003074577994734 and the frozen reference by 0.0005416056681633. The original frozen go-forward pointer is unchanged.

Authoritative receipt: [fresh_direct_mil_response_supervised_best_2026-09-28.json](../configs/fresh_direct_mil_response_supervised_best_2026-09-28.json). It pins executed source, factory, exact checkpoint/key/data hashes, ViperCloud revision, protocol and verification. Status is research result below the target, not a promoted go-forward model.

The earlier old-predictor distillation result was rejected for this requirement. Its approximately0.58 score is not included as a fresh response-supervised success. Its receipt remains explicitly marked rejected.

All six new panels start teacher, student/GNN and shared metric afresh. They use no historical predictor weights, outputs, probability distributions, queries or activation targets. Measured FIT responses provide the underlying supervision. The staged student aligns to keys from the new teacher trained inside that same run. Fixed upstream biological descriptors and FIT-derived preprocessing are retained; those preprocessing models are not jointly retrained.

| Experiment | Run | Best TUNE | Best HOLD | Selected checkpoint |
|---|---|---:|---:|---|
| Joint from first update | [36367378440](https://github.com/pvd232/rico-rebuild/actions/runs/36367378440) | 0.344124258634 | 0.572124083342 | standard_response_s20 |
| Fresh staged metric-capacity screen | [36367902168](https://github.com/pvd232/rico-rebuild/actions/runs/36367902168) | 0.349100554854 | 0.577415005722 | diagonal_student8 |
| Warmer retrieval and slower metric updates | [36368267550](https://github.com/pvd232/rico-rebuild/actions/runs/36368267550) | 0.348252003036 | 0.579686454896 | full_t012_student16 |
| Temperature refinement and second initialization | [36368593524](https://github.com/pvd232/rico-rebuild/actions/runs/36368593524) | 0.348270974431 | 0.579692542201 | full_t012_seed1_joint1 |
| Observed gene-space loss and teacher balance | [36369064684](https://github.com/pvd232/rico-rebuild/actions/runs/36369064684) | 0.348252003036 | 0.579686454896 | balanced_control_student16 |
| Query regularization and alignment | [36369501454](https://github.com/pvd232/rico-rebuild/actions/runs/36369501454) | 0.348304172779 | 0.579391553706 | align025_student16 |

The best checkpoint uses staged training: a fresh F+C FiLM teacher trained for40 epochs and selected at epoch15 by FIT-only LOO response correlation; a fresh student/GNN and full metric trained for16 minibatch epochs against observed FIT responses and that new teacher; then **exactly one joint optimizer step**. Both donor and query paths use live current teacher keys during joint refinement. More joint updates reduced HOLD. This result must not be described as joint optimization from the first update.

The separate joint-from-first-update screen reached0.5721240833424891. It tested80 full-FIT updates per arm, not an equal-update comparison with the staged recipe; this does not establish that all joint training schedules are incapable of matching0.58.

The learned scorer projects concatenated normalized query128 and Family64 through a trainable192x192 matrix, normalizes, and compares with donor teacherkey128+Family64 transformed by the same matrix. Its temperature is learned. There is no separate fixed5*cos(query,key)+4*cos(Family,Family) term. Family remains an input, and the original fixed Family-based KNN graph construction remains. Predictions retrieve the observed FIT210 coefficient values and use the existing decoder, gain1.1 and predicted-control shift. Only one model is active; no ensembles, checkpoint averaging or prediction averaging.

Observed behavior: neutral equal-block geometry with slower metric learning and a warmer initial temperature0.12 was substantially better than the initial joint cold-start screen. Larger metric freedom/longer training improved FIT while HOLD declined. Stronger query noise, reduced alignment, alignment within the learned geometry, observed5,000-gene PearsonDelta supervision and lower teacher loss weight did not improve the best HOLD score. Teacher and student metric-gradient cosines were0.987–0.989 in the loss-balance audit, so that experiment did not support gradient conflict as the bottleneck.

Initialization sensitivity remains: at matched initial temperature0.115, seed123460 reached HOLD 0.579638230289; seed123461 reached only 0.574054113527 (TUNE 0.350242099916). This is not a seed-robust result.

All204 saved checkpoints across six panels were replayed in fresh processes, with maximum key/prediction/score error0. Every gradient-recomputation preflight matched ordinary backpropagation exactly on actual FIT examples. Cloud publishers individually verified all artifact hashes before each run succeeded. Inputs are FIT-only for optimization; retrieval and all two-hop graph seeds exclude each FIT query's own response.

HOLD was repeatedly used for development and checkpoint selection at the user's direction. These are adaptive development scores, not untouched test estimates. TUNE is reported for every checkpoint.

| Receipt directory | Cloud revision | Saved checkpoints |
|---|---|---:|
| [fresh_response](fresh_response_20260927/RESULTS.md) | 956c91602accecf4618a6d564d01af23ff3ba1ac8a24de342c8f8780f6982ddd | 12 |
| [fresh_staged](fresh_staged_20260927/RESULTS.md) | d23e5bafdf4cf5167dee0ab030f1ed5520071e6dcdacec03f29e1816a7805d51 | 32 |
| [fresh_tempered](fresh_tempered_20260927/RESULTS.md) | a9235c682e8789e6924bd520fceac34946672cc5393b5552006dbb1bb57fa537 | 40 |
| [fresh_narrow](fresh_narrow_20260927/RESULTS.md) | 60f3bb79193158f7f384a08c1236a611af011f260a6b762c0148eff829cec1c4 | 40 |
| [fresh_gene](fresh_gene_20260927/RESULTS.md) | 1c7547bacbc0a43a0c0e4595a113bdb297427eefd4a8beebb5a79d43dfd006de | 40 |
| [fresh_regularized](fresh_regularized_20260927/RESULTS.md) | c304508ebf1b4c67087d5f73441d614a592bbdf2196e28d6e3a9de20dfc53643 | 40 |

For continued work, start from the authoritative receipt and the executed source rather than any report describing prior-predictor distillation. The best fresh checkpoint is available for analysis, but it has not replaced the frozen0.5802341478686899 baseline.

## Crossed seed diagnostic follow-up

The controlled eight-arm diagnostic identifies teacher initialization as the largest contributor to the observed HOLD sensitivity (mean paired effect−0.003886), followed by teacher epoch15→30 (−0.000964) and student initialization (−0.000876). Both original curves reproduced exactly; all students stopped at16 epochs. See [the full crossed diagnostic](seed_cross_20260928/RESULTS.md) and [its exact receipt](seed_cross_20260928/receipt.json). This follow-up does not change the frozen go-forward or the previously pinned best-fresh checkpoint.

## Teacher stabilization follow-up (2026-09-28)

Observed-response coordinate anchoring reduced teacher-seed sensitivity across three fresh teachers and two student seeds. Mean HOLD rose from 0.576843 to 0.578143; the strongest anchored score was 0.578874. The original frozen pointer remains unchanged. See [the verified comparison](TEACHER_STABILIZATION_2026-09-28.md) and [the exact research receipt](../configs/fresh_direct_mil_response_coordinate_anchor_research_2026-09-28.json).
