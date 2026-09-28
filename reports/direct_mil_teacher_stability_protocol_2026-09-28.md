# Observed-response teacher stabilization

The crossed teacher/student diagnostic isolated teacher initialization as the dominant contributor to the two-run HOLD gap. A subsequent FIT-only analysis found about0.990 correlation between the two teachers' retrieved coefficient predictions, but only65% overlap among top16 donors. Teacher cosine kernels correlated0.912; optimal orthogonal alignment raised mean paired key cosine from approximately0 to0.888. Thus coordinate ambiguity and nonidentical neighborhoods are both present; neither is yet established as the performance cause.

Four variants are compared with both teacher seeds123460/123461 and both student seeds123460/123461. All teachers stop at fixed epoch15, all students at fixed epoch16. The initial learned metric is identity192 and its initial temperature is0.115. FIT data, shuffles, upstream preprocessing, graph, optimizer schedules and student objectives are identical. Primary comparison uses all16 endpoints at16; secondary uses matched student8. No joint refinement and no best-HOLD checkpoint selection.

| Variant | Teacher change |
|---|---|
| control | Existing reconstruction plus leave-one-out response retrieval |
| rotate | Same freshly trained control teacher, followed by an orthogonal rotation toward canonical FIT-response coordinates; every teacher-to-teacher cosine similarity is preserved |
| response_kl01 | Add0.1 times KL from an observed-response donor distribution to the teacher's donor distribution during fresh teacher training |
| response_kl1 | The same regularizer at weight1 |

All supervision is derived from measured FIT responses. For perturbationp, standardize its observed210-dimensional coefficient vector by FIT mean/std, normalize the resulting row, and compute cosine similarity to every other FIT response. The target donor probabilities are softmax(similarity/0.1), with self excluded. This distribution contains no outputs, probabilities, activations or weights from an older model. The teacher probabilities use its live query key and the detached epoch-refreshed bank, as in the unchanged teacher objective. KL(q_observed || p_teacher) adds a constraint on donor allocation beyond the existing loss on the reconstructed weighted response.

The coordinate target is constructed from the top128 right singular vectors of the same standardized FIT coefficient matrix, with signs fixed by largest-magnitude loadings. Project and normalize each FIT row. Solve orthogonal Procrustes from the newly trained teacher keys to these coordinates and store the rotation. It is fitted only on observed FIT data and is used consistently for teacher keys and student alignment. It changes coordinates without altering the teacher's reconstruction head or pairwise key cosines. The learned student metric may subsequently evolve as usual.

Control and KL teachers are each freshly trained within this run (six15-epoch trajectories). Rotation reuses the corresponding control teacher from this same run so its geometry-preserving effect is isolated. All16 student/GNN/metric trajectories start fresh. Upstream descriptors, coefficient basis, graph and control readout remain fixed verified inputs. Ensembles and prior-predictor distillation are prohibited.

Teacher training LR0.001, AdamW decay0.0001, minibatch128 and gradient clip5 are unchanged. Student LR0.001 through8 then0.0003 through16; metric LR is one tenth. Its objective remains raw coefficient MSE+0.2 correlation+raw cosine alignment to the new teacher+0.1 metric Gram regularization. Save student0/8/16 for48 replayable checkpoints.

Preflight checks the unchanged teacher forward against the existing factory exactly, response-KL gradients reach the teacher, self masking produces finite gradients, and orthogonal rotation preserves cosine Gram matrices within1e-6. For real full-FIT rotations, repeat the Gram preservation assertion. During student training, verify teacher weights and keys remain fixed. All four control combinations must reproduce their committed seed_cross epoch15 teacher curves at student0/8/16 within1e-7; those old scores are read after training only as verification, never targets. Replay every checkpoint in a fresh process and verify every cloud file.

Interpretation: report each seed combination, mean and worst HOLD, mean TUNE, teacher-seed gaps, paired effects relative to control, and between-seed neighborhood/coordinate similarity. A smaller seed gap produced solely by degrading the strong run is not evidence of useful stabilization. These are two teacher and two student seeds in an adaptively examined development setting, not population robustness or untouched-test estimates. Original frozen pointer and other model streams remain unchanged.
