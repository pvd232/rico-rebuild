# Teacher stabilization: observed-response coordinate anchoring

**Result:** the coordinate anchor substantially reduced teacher-initialization sensitivity in the three tested teacher seeds, increased mean and worst-case HOLD, and confirmed positively on a previously unused teacher seed. It did not reach 0.58 or beat the strongest original control. The original frozen go-forward is unchanged.

The authoritative research receipt is [fresh_direct_mil_response_coordinate_anchor_research_2026-09-28.json](../configs/fresh_direct_mil_response_coordinate_anchor_research_2026-09-28.json). It pins all six anchored endpoints individually; none are ensembled.

## What changed

Let C be the measured FIT 210-dimensional coefficient matrix standardized by FIT means and standard deviations. Compute its right singular vectors V128, fixing each vector sign so its largest absolute loading is positive. For each FIT perturbation define u_p = normalize(C_p V128). Add L_anchor = mean_p[1 - cos(k_p, u_p)] to the existing teacher reconstruction and leave-one-out retrieval losses, with weight 1.

The basis preserves 81.6384% of standardized FIT response energy. It is computed solely from measured FIT responses. No historical predictor provides weights, queries, keys, predictions, donor probabilities or activation targets. Teacher, student/GNN and learned metric start afresh; biological descriptors and FIT-derived input preprocessing remain fixed.

This term gives the teacher a shared coordinate reference grounded in observations while retaining the original two teacher branches. It is used during teacher training only. The teacher then freezes and the student learns its descriptor-based queries as before. No additional response from an inference query is needed.

## Matched comparison

All runs use teacher epoch 15 / student epoch 16, initial temperature 0.115, the same optimization schedules, and zero joint updates. These epochs were fixed before each panel. The table averages individual model scores; it does not average predictions.

| Metric across three teachers × two students | Control | Coordinate anchor |
|---|---:|---:|
| Mean HOLD | 0.576842694593 | 0.578142656941 |
| Worst HOLD | 0.574848930508 | 0.577528730640 |
| Best HOLD | 0.579629846723 | 0.578873846125 |
| HOLD range | 0.004780916215 | 0.001345115485 |
| Mean TUNE | 0.348825077387 | 0.349149672708 |

| Teacher seed | Student seed | Control HOLD | Anchor HOLD | HOLD change | Control TUNE | Anchor TUNE |
|---|---|---:|---:|---:|---:|---:|
| 123460 | 123460 | 0.579629846723 | 0.577703184498 | -0.001926662225 | 0.348403435437 | 0.348771472814 |
| 123460 | 123461 | 0.578790759546 | 0.578873846125 | +0.000083086579 | 0.349469854169 | 0.349915716548 |
| 123461 | 123460 | 0.575762265535 | 0.577751930083 | +0.001989664549 | 0.348221020124 | 0.348405823181 |
| 123461 | 123461 | 0.574848930508 | 0.578636693257 | +0.003787762749 | 0.350117393445 | 0.349449173740 |
| 123462 (confirmation) | 123460 | 0.575065853325 | 0.577528730640 | +0.002462877315 | 0.348356077152 | 0.348561434105 |
| 123462 (confirmation) | 123461 | 0.576958511924 | 0.578361557041 | +0.001403045117 | 0.348382683996 | 0.349794415861 |

| Student initialization held fixed | Teacher HOLD range: control | Teacher HOLD range: anchor |
|---|---:|---:|
| 123460 | 0.004563993398 | 0.000223199444 |
| 123461 | 0.003941829038 | 0.000512289084 |

Mean HOLD improves by 0.001299962347; worst-case HOLD improves by 0.002679800132. Five of six matched pairs improve, but the strongest original pairing loses 0.001926662225. Student initialization sensitivity remains. Three teacher seeds are evidence of improvement, not a population robustness guarantee.

Teacher 123462 was not used to choose the recipe. At fixed student epoch 16, the anchor improves its two HOLD scores by 0.002462877315 and 0.001403045117; TUNE improves in both. This is confirmation against a new initialization, not a fresh held-out data set. HOLD has repeatedly been used for adaptive development.

## Why this is informative

The starting diagnostic found raw teacher-key mean cosine near 0 across the first two initializations, but cosine Gram correlation 0.9125 and Procrustes-aligned key cosine 0.8882. This suggested coordinate ambiguity alongside genuine neighborhood variation. Pure post-training rotation preserved teacher geometry but did not cleanly remove downstream seed sensitivity. Weak observed-response donor KL improved the floor modestly, while stronger KL degraded both teacher retrieval and downstream scores.

Training with an observed-response coordinate anchor was the clearest stabilization intervention. Across the first two teacher seeds, raw key agreement becomes 0.8697 while Gram correlation is 0.9144. Teacher FIT retrieval correlation decreases from about0.74 to0.72, despite improved downstream mean/floor. Better FIT teacher retrieval alone therefore did not explain downstream performance. The anchor changes both coordinates and learned geometry; these experiments do not isolate a single causal property.

See [the three-teacher geometry measurements](teacher_anchor_confirm_20260928/three_teacher_geometry.json) and [the initial geometry diagnostic](teacher_geometry_20260928/analysis.json). The supervised anchor encourages a reproducible, response-grounded representation; it does not remove the student optimization problem.

## Screening and confirmation receipts

| Panel | Run | Student trajectories | Saved checkpoints |
|---|---|---:|---:|
| [teacher_stability](teacher_stability_20260928/RESULTS.md) | [36394074348](https://github.com/pvd232/rico-rebuild/actions/runs/36394074348) | 16 | 48 |
| [teacher_anchor](teacher_anchor_20260928/RESULTS.md) | [36394624253](https://github.com/pvd232/rico-rebuild/actions/runs/36394624253) | 16 | 48 |
| [teacher_anchor_confirm](teacher_anchor_confirm_20260928/RESULTS.md) | [36395019174](https://github.com/pvd232/rico-rebuild/actions/runs/36395019174) | 4 | 12 |

The first panel screened unchanged teacher, orthogonal coordinate rotation, and observed-response donor KL weights 0.1/1. The second screened weak KL plus rotation and coordinate-anchor weights 0.1/1. The third fixed control versus coordinate weight 1 on unseen teacher 123462; no recipe or checkpoint tuning was performed on that confirmation.

All 108 saved checkpoints across these three panels reproduced keys, predictions and scores exactly in fresh processes. Every cloud file was individually hash-verified. Matched control trajectories reproduced the earlier crossed-seed diagnostic exactly; the generalized third-seed model factory reproduced all four known initial parameter states before using the new seed.

The current evidence supports coordinate anchoring as a research starting point for more stable fresh training. It does not justify replacing the frozen 0.580234 reference. There is no ensemble and no change to configs/direct_mil_go_forward.json.

## Student continuation and fading-anchor follow-up

Both follow-up experiments are complete and verified. Constant-anchor continuation to student32 improved six-run mean HOLD to0.578418. On four matched runs, fading the teacher anchor from1 to0.1 reached mean HOLD0.578697 and best HOLD0.579191 at student32, with mean TUNE0.348985. The target0.58 remains unmet; the original frozen pointer is unchanged. See [the full comparison and exact model receipts](ANCHOR_CONTINUATION_AND_FADE_2026-09-28.md).
