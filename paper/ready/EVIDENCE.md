# Submission draft evidence ledger

The review report is separate from the live manuscript. The historical K562 check-in verifies the evidence bytes and scalar extraction; it is not a retroactive certification of training. Native RPE1 and solver runs have separate verified receipts. K562 HOLD has informed development; RPE1 HOLD is sealed.

## Selected scalar fields

| Semantic key | Exact retained value | Run | Original source |
|---|---:|---|---|
| `transfer.hopfield.ridge.tune.pearson_delta` | 0.657384521 | `01MAJW0GMS0ECFF58WPMDE7PNS` | transfer_tune.csv |
| `transfer.hopfield.ridge.hold.pearson_delta` | 0.607076513 | `01MAJW0GMS0ECFF58WPMDE7PNS` | transfer_hold.csv |
| `transfer.hopfield.graph_off.tune.pearson_delta` | 0.656742014 | `01MAJW0GMS0ECFF58WPMDE7PNS` | transfer_tune.csv |
| `transfer.hopfield.graph_off.hold.pearson_delta` | 0.612913368 | `01MAJW0GMS0ECFF58WPMDE7PNS` | transfer_hold.csv |
| `transfer.hopfield.graph.tune.pearson_delta` | 0.664187477 | `01MAJW0GMS0ECFF58WPMDE7PNS` | transfer_tune.csv |
| `transfer.hopfield.graph.hold.pearson_delta` | 0.620821814 | `01MAJW0GMS0ECFF58WPMDE7PNS` | transfer_hold.csv |
| `control.matched.pooled_global.repeated_mean.tune.pearson_delta` | 0.673125927 | `01MAJW0GMS0ECFF58WPMDE7PNS` | paired_cells.json |
| `control.matched.pooled_global.repeated_mean.hold.pearson_delta` | 0.628318558 | `01MAJW0GMS0ECFF58WPMDE7PNS` | paired_cells.json |
| `control.matched.unrestricted_ot.repeated_mean.tune.pearson_delta` | 0.673758125 | `01MAJW0GMS0ECFF58WPMDE7PNS` | paired_cells.json |
| `control.matched.unrestricted_ot.repeated_mean.hold.pearson_delta` | 0.632898939 | `01MAJW0GMS0ECFF58WPMDE7PNS` | paired_cells.json |
| `control.matched.within_gem_ot.repeated_mean.tune.pearson_delta` | 0.675275192 | `01MAJW0GMS0ECFF58WPMDE7PNS` | paired_cells.json |
| `control.matched.within_gem_ot.repeated_mean.hold.pearson_delta` | 0.633727369 | `01MAJW0GMS0ECFF58WPMDE7PNS` | paired_cells.json |
| `mil.model_g.mean.tune.pearson_delta` | 0.673264116 | `01MAJW0GMS0ECFF58WPMDE7PNS` | mil_g_release.json |
| `mil.model_g.mean.hold.pearson_delta` | 0.634071206 | `01MAJW0GMS0ECFF58WPMDE7PNS` | mil_g_release.json |
| `hopfield.loss_ablation.calibrated.hold.pearson_delta` | 0.604833694 | `01MAJW0GMS0ECFF58WPMDE7PNS` | hopfield_loss_20261220.json |
| `hopfield.loss_ablation.kl_only.hold.pearson_delta` | 0.604366705 | `01MAJW0GMS0ECFF58WPMDE7PNS` | hopfield_loss_20261220.json |
| `hopfield.loss_ablation.equal_gradient.hold.pearson_delta` | 0.601527843 | `01MAJW0GMS0ECFF58WPMDE7PNS` | hopfield_loss_20261220.json |
| `hopfield.loss_ablation.mse_only.hold.pearson_delta` | 0.594828887 | `01MAJW0GMS0ECFF58WPMDE7PNS` | hopfield_loss_20261220.json |
| `efficiency.hopfield.refit.n1703.hold.pearson_delta` | 0.609722763 | `01MAJW0GMS0ECFF58WPMDE7PNS` | gpu01_scores.csv |
| `efficiency.hopfield.refit.n426.hold.pearson_delta` | 0.552429029 | `01MAJW0GMS0ECFF58WPMDE7PNS` | gpu01_scores.csv |
| `efficiency.conditional_donor.graph.n852.hold.pearson_delta` | 0.608212091 | `01MAJW0GMS0ECFF58WPMDE7PNS` | transfer_hold.csv |
| `mil.inference_intervention.milmean.hold.pearson_delta` | 0.633515980 | `01MAJW0GMS0ECFF58WPMDE7PNS` | transfer_hold.csv |
| `mil.inference_intervention.milall.hold.pearson_delta` | 0.633011031 | `01MAJW0GMS0ECFF58WPMDE7PNS` | transfer_hold.csv |
| `mil.inference_intervention.milshuffle.hold.pearson_delta` | 0.632889060 | `01MAJW0GMS0ECFF58WPMDE7PNS` | transfer_hold.csv |
| `control.hard_gem.same_gem.mean.hold.pearson_delta` | 0.627036388 | `01MAJW0GMS0ECFF58WPMDE7PNS` | hard_gem_scores.json |
| `control.hard_gem.unrestricted_ot.mean.hold.pearson_delta` | 0.633201730 | `01MAJW0GMS0ECFF58WPMDE7PNS` | hard_gem_scores.json |
| `p7.tune.pearson_delta` | 0.674424857 | `01MAJRSW9RAXRDWQAKNXQP1JKX` | P7 native rescoring |
| `p7.hold.pearson_delta` | 0.633734879 | `01MAJRSW9RAXRDWQAKNXQP1JKX` | P7 native rescoring |
| `p7.seed_123465.tune.pearson_delta` | 0.678337371 | `01MAJRSW9RAXRDWQAKNXQP1JKX` | P7 native rescoring |
| `p7.seed_123465.hold.pearson_delta` | 0.634549420 | `01MAJRSW9RAXRDWQAKNXQP1JKX` | P7 native rescoring |

## Linear/kNN readout probe (Table 1)

The means below were recomputed from all 272 rows of `paper/evidence/overnight/sources/stage1_hold.csv`.

| Column | Mean |
|---|---:|
| `Family64_linear` | 0.570282522 |
| `Family64_knn` | 0.584903296 |
| `off_linear` | 0.561539761 |
| `off_knn` | 0.588681776 |
| `graph_linear` | 0.575148021 |
| `graph_knn` | 0.603086496 |

## Methods and claim boundaries

| Claim or section | Exact source | Scope |
|---|---|---|
| Data, QC and control-bank construction | `docs/CELL_LINE_TRANSFER_INVENTORY.md`; `paper/latex/metrics.tex`; `paper/evidence/overnight/README.md` | Rebuilt atlas vs historical evaluation surface explicitly separated |
| Graph G student and initialization | `experiments/gnn_neighborhood_verified/replication/METHODS.md` | 256 annotation, 112 STRING, 64 graph-message coordinates; FIT only |
| Asymmetric retrieval and response keys | `src/rico/domain/hopfield/asymmetric/retrieval.py`, `training.py`, `key_geometry.py`, `src/rico/stages/hopfield/sources.py` | Query/key paths distinct, same encoder, zero correction for transfer |
| K562 9-way paired transfer, intervals, trimming | `paper/evidence/overnight/sources/transfer.md` | Reported external training, later verified check-in; conditioning on fitted models |
| Control matching and budget design | `paper/evidence/overnight/README.md`, `sources/transfer.md`, `sources/gpu01_design.md` | Within-GEM OT also lane-whitens; fixed historical scoring surface |
| RPE1 target fit and source-exposure tally | `docs/CELL_LINE_TRANSFER_INVENTORY.md` | Four matched pairs, 11 fits, TUNE only; 235/272 HOLD source FIT-exposed |
| Native RPE1 score values | `experiments/rpe1_transfer_evidence/records/transfer-runs.json` and exact per-run selection artifacts | Matching generation proofs; no HOLD scores |
| Native NNLS | `experiments/rpe1_nnls_benchmarks/records/nnls-benchmarks.json` | Three repeats per hardware/size; same objective RMSE, numerical tolerance |
| Native POT, NMF, Lean exact consensus | `experiments/rpe1_benchmark_evidence/records/commodity-benchmarks.json`; `docs/CONTROL_STACK_BENCHMARK.md` | Matched numerical inputs; fixed-iteration NMF objectives differ; ten exact certificates |

**Review risk**: the graph study is not a prospective published benchmark, the source graph contains source FIT outcomes and the target fits are not zero-shot. No universal causal or state-of-the-art claim is made. Source graph-off is an inference intervention; a retrained graph-free comparator would strengthen the mechanism claim.

**Compile**: use the existing VIPER Paper API with source paper/ready/report.tex and results paper/evidence/results.json. Seven selected numerical citations are compiled from the semantic registry; other displayed values are drawn from the ledger above. The main body has five pages, followed by references and a systems appendix.
