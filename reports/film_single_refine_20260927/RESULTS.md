# Single FiLM continuation: 0.58 reached

The selected **single F+C FiLM + original spectral-G student** reaches **0.5802341479 HOLD PearsonDelta**, up from **0.5799592862** with the same readout. The gain is **0.0002748616**. Exactly one student checkpoint is active; neither predictions nor checkpoint weights are averaged. Ensembles are prohibited by the [architecture policy](../../configs/direct_mil_architecture_policy.json).

The change is one additional FIT-only training epoch at learning rate **0.0001**, starting from the verified 16-epoch FiLM graph/student checkpoint. The selected model has **17 total student epochs**, a fresh AdamW optimizer for continuation, weight decay 0.0001, batch size 128, and gradient clipping at 5. Graph and student parameters update together. The FiLM teacher, original spectral-PPI graph topology, upstream representations, control predictor and scoring population remain the same.

The readout remains response gain **1.1** and control-shift ridge penalty **1,000,000**. Saved readout parameters contain only the shift coefficients and response gain. The student uses the aligned training/inference retrieval scorer: 5 times query/key cosine plus 4 times Family64 cosine. This result uses seed 123460.

The [frozen configuration](../../configs/frozen_direct_mil_fc_spectral_film_single_058_candidate_2026-09-27.json) and [go-forward pointer](../../configs/direct_mil_go_forward.json) pin this result. The prior ensemble result remains historical and excluded.

## Search and evaluation

Three independent continuations started from the same epoch-16 weights, using learning rates 0.0001, 0.0003 and 0.001. Checkpoints were evaluated after 1, 2, 4 and 8 additional epochs, with the original and calibrated readouts. Including the baseline, the panel contains 13 separate checkpoints and 26 readout evaluations. Each row uses one model. Five continuation/readout configurations crossed 0.58.

HOLD was used for selection at the user's direction; TUNE is diagnostic only. This is a HOLD-selected development result on the original frozen current-treated/current-controls scoring population, evaluated at one seed. No independent-test or multi-seed robustness claim is made.

| Configuration | Total student epochs | HOLD PearsonDelta | TUNE PearsonDelta |
| --- | ---: | ---: | ---: |
| baseline_original | 16 | 0.5792246572 | 0.3488640340 |
| baseline_calibrated | 16 | 0.5799592862 | 0.3483182378 |
| lr0.0001_e1_original | 17 | 0.5796066917 | 0.3494521293 |
| lr0.0001_e1_calibrated | 17 | 0.5802341479 | 0.3487641058 |
| lr0.0001_e2_original | 18 | 0.5792846801 | 0.3494884535 |
| lr0.0001_e2_calibrated | 18 | 0.5799317364 | 0.3488188744 |
| lr0.0001_e4_original | 20 | 0.5795393142 | 0.3498048465 |
| lr0.0001_e4_calibrated | 20 | 0.5801809836 | 0.3491126362 |
| lr0.0001_e8_original | 24 | 0.5795899407 | 0.3496148993 |
| lr0.0001_e8_calibrated | 24 | 0.5802266347 | 0.3488977577 |
| lr0.0003_e1_original | 17 | 0.5791782000 | 0.3494533447 |
| lr0.0003_e1_calibrated | 17 | 0.5798539512 | 0.3487704993 |
| lr0.0003_e2_original | 18 | 0.5792789766 | 0.3498240089 |
| lr0.0003_e2_calibrated | 18 | 0.5798739897 | 0.3491046896 |
| lr0.0003_e4_original | 20 | 0.5794221207 | 0.3498568949 |
| lr0.0003_e4_calibrated | 20 | 0.5800183856 | 0.3491423982 |
| lr0.0003_e8_original | 24 | 0.5794389505 | 0.3495331694 |
| lr0.0003_e8_calibrated | 24 | 0.5800880600 | 0.3487874717 |
| lr0.001_e1_original | 17 | 0.5790164864 | 0.3493428298 |
| lr0.001_e1_calibrated | 17 | 0.5797737840 | 0.3485840163 |
| lr0.001_e2_original | 18 | 0.5790681596 | 0.3497487777 |
| lr0.001_e2_calibrated | 18 | 0.5796971871 | 0.3490854445 |
| lr0.001_e4_original | 20 | 0.5781467236 | 0.3494872000 |
| lr0.001_e4_calibrated | 20 | 0.5788161350 | 0.3487021226 |
| lr0.001_e8_original | 24 | 0.5786043520 | 0.3490601980 |
| lr0.001_e8_calibrated | 24 | 0.5792359572 | 0.3483060494 |

## Reproduction and persistence

An independent process reconstructed the teacher, graph/student checkpoints and readouts. Prediction and score replay errors were **0.0**, including the selected saved checkpoint and readout. The previous single-model baseline also reproduced with zero drift. See [replay evidence](runner_verification.json), [selection](selected_model.json), [model hashes](model_manifest.json) and [raw results](results.json).

Executed source commit: `c0359bbafaec39c9f0c62f3a27d4698cb69038cf`.

GitHub [run 36338557029](https://github.com/pvd232/rico-rebuild/actions/runs/36338557029) completed training, fresh-process replay and ViperCloud publication/verification successfully. Its overall conclusion is **failure solely because both GitHub artifact-upload steps hit the storage quota**. The JSON records in this directory were recovered directly from the L4 over SSH; checkpoints were already saved and verified in ViperCloud. The [run record](github_run.json) preserves the step outcomes.

ViperCloud revision: `ea8cec297be1e76027a34c22c6243ba523d1880991eec7a00d2441d2c4d71566`.

Cloud prefix: `experiments/direct_mil_film_single_refine/36338557029-1/`. All **89 files / 150248988 bytes** were verified; see [cloud receipt](cloud_results.ref.json).

Selected student: `selected/student.pt`, SHA256 `94d2bd79998f71c8b99e027709df8190d2f0bf2892219cde093ab1293d4b9c04`.

Teacher: `teacher.pt`, SHA256 `6c5c0dc42ca3b3c3257d2de27b3804365840cecc90e56f73ed272c2026c86a90`.

Readout: `selected/readout_parameters.npz`, SHA256 `e9cf76476fdfd8969cccabdad47dff8cd7be4eb1e811258e0be5f9deab1c9aad`.
