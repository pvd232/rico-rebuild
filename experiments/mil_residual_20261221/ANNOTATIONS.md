# Can MIL learn identity without Response64?

## Plan before training

The primary comparison is learn64 against the [matched epoch-nine base](FINAL.md), TUNE 0.667819 and HOLD 0.630275. Replace the response-supervised initialization with the leading right singular vectors of the FIT-standardized annotation matrix. Initialize the teacher covariates, student identity and graph proxy similarities from this map. The teacher learns from FIT cell bags and keeps its annotation covariates fixed. The student updates one shared projection for queries and donors. Give the student no auxiliary identity targets. Retain the interaction block, 403 masked annotation rows, fresh teachers, direct reconstruction head, process initialization, zero explicit control width, 0.75 joint residual, residual reliability weighting at inference and the same training schedule through epoch nine. Reuse the earlier individual-model scores as references.

Use seeds 123464, 123465 and 123466 for every variant. The annotations cover all 2,057 genes. Estimate scales and singular vectors on the 1,703 FIT rows only. Retain the graph's unlabeled neighbors. Use the same global response benchmark, averaging within-perturbation gene Pearson Δ over 82 TUNE and 272 HOLD perturbations and then over runs. Score both splits together on the scoring host. No automated selection or ensembles. Compute paired percentile intervals from 20,000 perturbation resamples after averaging differences across seeds. This is an exploratory direct sweep outside VIPER.

| Arms | Intervention |
|---|---|
| learn64, learn128, learn256 | Train the full SVD-initialized projection end to end through the student losses. |
| fixed64, fixed128, fixed256 | Freeze the corresponding annotation map. The rest of MIL trains normally. |
| rank64, rank256 | Restrict changes to the projection to a rank-eight update, initialized at zero. |
| random64 | Start a full trainable map from a seeded random projection with FIT normalization. |
| graph64 | As in learn64, refresh proxy neighborhoods and differentiate through eligible donor similarities. |

The wider arms also change network dimensions and the noise draw width. Compare learning against freezing within each width. The graph arm retains the original self and hidden-donor exclusions. Every arm still needs measured FIT responses for the teacher, loss, graph observations and donor values. The question concerns independence of identity construction from the response-coordinate targets.

## Graph follow-up

After launching the ten configurations, we added [a direct-path ablation](graph_route.py). Each graph64 seed trains again with the annotation slots set to zero on both sides of student retrieval and the corresponding noise set to zero. Interaction features remain. The student can still use annotations through the graph's donor similarities. The teacher retains its initial SVD64 features in both conditions. Only the route into the student changes.

Two additional checks at inference hold each checkpoint fixed. The initial condition restores the original SVD proxy similarities. The silenced condition removes the projected graph message from the student. Both are sensitivity checks. A model trained from scratch without the graph could compensate for its absence.

The [intervention script](identity_probe.py) introduces supervised information only during diagnostic replay. For each graph64 checkpoint it varies either the proxy cosine matrix or the FIT teacher key matrix toward that of the matched baseline. The cosine matrices live on a common gene-by-donor axis. Before mixing keys, estimate an orthogonal Procrustes rotation on FIT and normalize mixed keys. Each intervention holds the other input fixed. This measures compatibility with the trained model, without identifying what would happen if the teacher or proxy were changed throughout training.

For the baseline, let K be the FIT annotation Gram matrix divided by its largest eigenvalue. Two updates from zero yield fitted values H Y with H = 2K − K² and centered FIT response coordinates Y. Subtract a fraction of each diagonal term Hᵢᵢ Yᵢ from the corresponding student's FIT donor identity in the original standardized units. Keep the student updates, queries, proxy graph, teacher, means and scales fixed. This is a partial intervention on a fitted model. It leaves indirect dependence through the other donors and preprocessing intact.

## Results

The ten planned arms and the graph follow-up account for 33 new fits. Each row averages scores from three separate models. The first three rows reuse matched references. Frozen Control64 already removes Response64 from identity construction. Its two-step annotation map uses control fractions measured in perturbation-labelled cells projected onto control programs. The remaining rows remove that identity supervision as well.

| Identity and student | TUNE | HOLD |
|---|---:|---:|
| Response64, trainable reference | 0.667819 | 0.630275 |
| Response64, frozen | 0.667449 | 0.630340 |
| Control64, frozen | 0.663203 | 0.626490 |
| SVD64, fixed | 0.660518 | 0.619467 |
| SVD64, rank-eight update | 0.660556 | 0.619527 |
| SVD64, full update | 0.660629 | 0.619743 |
| SVD128, fixed | 0.663100 | 0.620602 |
| SVD128, full update | 0.663213 | 0.620953 |
| SVD256, fixed | 0.663171 | 0.623973 |
| SVD256, rank-eight update | 0.663141 | 0.624084 |
| SVD256, full update | 0.663088 | 0.624379 |
| Random64, full update | 0.663745 | 0.621570 |
| SVD64, learned graph and direct annotations | 0.661647 | 0.620727 |
| SVD64, annotations through the graph alone in the student | 0.661740 | 0.620785 |

Against the trainable reference, the planned SVD64 comparison lost 0.010532 HOLD (paired 95% interval −0.016378 to −0.005241). Increasing the width to 256 recovered 0.004636. Fine-tuning at width 256 gained 0.000406 over freezing. Random64 led TUNE among the new fits. SVD256 with full updates scored highest on HOLD, 0.005896 below the reference and 0.002111 below Control64. The latter interval spans zero (−0.005572 to +0.001273). These exploratory intervals capture perturbation sampling conditional on the observed seeds, with no adjustment for multiple comparisons.

## Where does the initialization matter?

Learning graph similarities improved SVD64 by 0.000983 HOLD (0.000353 to 0.001685). The model learns weights through similarities on eligible donors. Discrete neighbor selection and the supplied interaction edges remain separate from that gradient. Rerouting the student's annotation information entirely through the graph changed HOLD by +0.000058 (−0.001268 to +0.001301). This experiment retains interaction features and the teacher's annotation covariates.

| Inference intervention | Direct and graph HOLD | Graph route HOLD |
|---|---:|---:|
| Unmodified | 0.620727 | 0.620785 |
| Restore initial proxy similarities | 0.619899 | 0.619097 |
| Silence graph messages | 0.612902 | 0.611023 |

Silencing takes away the whole graph message, including measured FIT information. Restoring initial similarities isolates the smaller contribution from updating similarities. Neither comparison estimates the effect of training without a graph.

| Fraction changed at inference | Substitute Response64 proxy similarities, graph64 HOLD | Substitute aligned teacher keys, graph64 HOLD | Subtract diagonal contribution, reference HOLD |
|---:|---:|---:|---:|
| 0% | 0.620727 | 0.620727 | 0.630275 |
| 25% | 0.622249 | 0.620630 | 0.630312 |
| 50% | 0.623311 | 0.620468 | 0.630289 |
| 75% | 0.623515 | 0.620236 | 0.630071 |
| 100% | 0.623662 | 0.619929 | 0.628197 |

Restoring supervised proxy similarities recovers 0.002935 of the 0.009548 gap, about 31%. Half substitution already recovers 88% of this effect. Aligned teacher keys alone reduce the score by 0.000797. This points to donor choice and weighting as a useful intervention. The teacher also shapes training, which this swap cannot test. The diagonal experiment leaves other pathways intact. All substitutions involving Response64 belong to the diagnostics.

## Training dynamics

| Arm | Teacher retrieval coefficient loss, epoch 34 | Student alignment loss, epoch 9 | Native TUNE change, epochs 7–9 |
|---|---:|---:|---:|
| Trainable reference | 0.709353 | 0.296415 | −0.000047 |
| Control64 | 0.709405 | 0.333142 | +0.001295 |
| Full SVD64 | 0.710798 | 0.351579 | +0.002024 |
| Learned graph SVD64 | 0.710798 | 0.346080 | +0.002271 |
| Graph route SVD64 | 0.710798 | 0.349442 | +0.001903 |
| Full SVD256 | 0.707883 | 0.328246 | +0.001644 |

The teacher retrieval loss varies little. Student alignment is worse for all the annotation-initialized arms shown. Native TUNE, measured before donor reliability weighting, was still improving in those arms at the common cutoff. Nine epochs compare performance under the same schedule. Convergence remains open.

A follow-up could extend the same schedule for both references and the annotation arms, then test learned graph similarities at width 256. To target donor quality directly, mask each FIT gene in turn and train the proxy to reconstruct its observed graph value from eligible FIT donors. Exclude self and hidden donors. This would introduce a FIT response loss during training while preserving annotation-only initialization. These follow-ups have not run.

## Reproduction

Run `python experiments/mil_residual_20261221/raw_report.py` at the repository root. The [report generator](raw_report.py) checks the matched IDs and seed coverage, reproduces the original checkpoint scores in the probes, and writes [the summary](raw.json) to stdout. Inputs are the [main sweep](archives/raw.zip), [interventions](archives/rawprobe.zip), [graph route](archives/rawroute.zip) and [previous comparisons](archives/final.zip). The archives contain scores and training records. The 33 checkpoint bundles were saved separately and checked against the scoring host's SHA-256 manifests.
