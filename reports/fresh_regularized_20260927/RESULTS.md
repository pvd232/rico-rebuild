# Fresh observed-response regularization results

This panel did not improve the best fresh response-supervised checkpoint. No historical teacher/student/metric weights or prior-model targets were used. Each arm uses a new teacher learned from observed FIT responses within this run, a fresh student/GNN, and a fresh shared full metric.

| Arm | Best checkpoint | TUNE | HOLD |
|---|---|---:|---:|
| noise02 | noise02_student16 | 0.348198397646 | 0.579220247309 |
| noise05 | noise05_joint8 | 0.347210501631 | 0.578399236475 |
| align025 | align025_student16 | 0.348304172779 | 0.579391553706 |
| metric_align | metric_align_student16 | 0.348291126643 | 0.578092768454 |

Gaussian input augmentation at 0.2 or 0.5 times FIT coordinate standard deviation uses real observed response targets; it affects only the query inputs and unobserved graph seed/text positions. Reducing raw cosine alignment to 0.25 and aligning in the shared learned metric also failed to improve HOLD. Continued training past student epoch16 degraded all four arms.

All 40 saved checkpoints reproduced keys, predictions and scores exactly in a fresh process. All four gradient-recomputation preflights matched ordinary backpropagation exactly.

Executed source: 6f2d0f5587f0920a5f225f973b43e142994fd118. GitHub run: 36369501454. ViperCloud revision: c304508ebf1b4c67087d5f73441d614a592bbdf2196e28d6e3a9de20dfc53643. All 202 cloud files individually verified.

HOLD was used for adaptive development selection; TUNE/HOLD labels never entered optimization. One active predictor per checkpoint; no ensembles. Original frozen pointer unchanged.
