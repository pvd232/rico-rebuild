# Fresh observed-response regularization

All teacher, student/GNN and unified-metric parameters begin at their fresh architectural initial values. No prior trained teacher/student/metric state, logits, queries, activations or probability targets are loaded. Fixed upstream FIT-derived data, descriptors, graph and readout inputs remain the same verified inputs used by the preceding fresh response panels.

The response teacher is trained within this run for 40 epochs and selected by FIT leave-one-out coefficient correlation. Each arm receives this same newly trained teacher and a fresh student and full 192-dimensional metric. This is staged training followed by joint refinement; it is not joint optimization from the first update.

Four arms use the same neutral identity metric and initial temperature 0.12:

| Arm | Difference |
|---|---|
| noise02 | Average clean and corrupted FIT-query losses; Gaussian noise 0.2 times each coordinate's FIT standard deviation |
| noise05 | The same augmentation at noise 0.5 |
| align025 | No augmentation; raw query-to-new-teacher cosine alignment weight 0.25 instead of 1 |
| metric_align | No augmentation; align the query and its new teacher key after the shared learned projection and normalization, including their Family64 descriptors |

Noise affects query descriptors and unobserved query-graph seed/text features only. Donor responses, donor descriptors, donor graph observations and the same-run teacher bank are clean. Targets remain actual measured FIT coefficients and this run's response-supervised teacher keys. Joint refinement and inference use clean inputs.

The retrieval target is the observed FIT response coefficient vector with self retrieval masked out. The student also minimizes 0.2 times one minus coefficient correlation and the stated alignment loss. The learned metric has a 0.1 Frobenius penalty on its Gram matrix's deviation from identity. Family is an input to the single learned metric; there is no separate fixed family-cosine score.

Student training: 24 minibatch epochs, LR 0.001 through epoch 8, 0.0003 through 16, 0.0001 through 24; metric LR is one tenth. Save epochs 0, 4, 8, 12, 16, 20, 24. Then eight full-FIT joint updates of teacher, student/GNN and metric with current differentiable teacher keys; LR 1e-5, 1e-4, 3e-5 respectively; save joint steps 1, 4, 8. The joint loss adds teacher direct coefficient/gene reconstruction and shared-metric leave-one-out retrieval against measured responses.

Preflight compares cached-output gradient recomputation with ordinary backpropagation for every arm. All 40 checkpoints must reproduce keys, predictions and scores in a fresh process before all artifacts are published and individually verified in ViperCloud.

TUNE and HOLD are evaluation-only. HOLD is explicitly used for adaptive development selection and is not an untouched test. One active student/predictor per checkpoint; no ensembles. The frozen go-forward pointer is unchanged.
