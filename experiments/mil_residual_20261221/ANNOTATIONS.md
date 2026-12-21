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
