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
