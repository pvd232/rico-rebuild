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

## Architecture-first revision

- Figure A maps the P7 historical driver `experiments/p7_checkin/source/seven.py`, P74–P76 trial records, and active MIL teacher, graph, retrieval, decoder and residual modules (`src/rico/domain/mil/`). Six separately normalized rank-32 fields, distinct role parameters, 4,502 pooled groups and query-conditioned sigmoid gates are recorded in the historical driver/config. The diagram combines shared components with P7-specific extensions; no additional prior is represented as a measured gain without an ablation.
- Figure B: matched historical display member `display.json` from P74–P76 checked-in evidence ZIPs (SHA-256 3ab80669b93f02922d246d5df84e4f41ff0f1dcbd8246b2edc1716e9f179e000). G is the matched B arm at epoch 16 (not the separately released G checkpoint); P6 and P7 share the three seeds and recipe. Exact TUNE/HOLD rows in `mil_composition.json`. P7 scores are independently rescored in 01MAJRSW9RAXRDWQAKNXQP1JKX.
- Figure C: `gates.npz` bytes independently SHA-256 checked against the P74/P75/P76 ExternalRun records (check-ins 01MAJRN14521DM3DV5F9ZG2WPV, 01MAJRN48MM2070BTX5T1TVPM5, 01MAJRN6TF3P5KJDR7FPH29RWR). All 82 TUNE names align, and each original score mean equals the retained P7 result. Report full-minus-one-field-zeroing delta per seed, not additive attribution or retraining. Exact arrays' derived means and support in `mil_composition.json`. Renderer: `paper/ready/render_mil.py`.
- Published comparisons: Piao et al., AdaPert ([arXiv:2602.18885v1](https://arxiv.org/html/2602.18885v1)), Table 1, reports K562 Pearson delta 0.619 / TxPert 0.580 / GEARS 0.298. Table 4 reports approximately 734 K562 training perturbations; RICO uses 1,703. Published metric and RICO evaluation are not verified identical. Earlier frozen RICO rerun on released TxPert membership: `experiments/txpert_split_20261005/README.md` and `results.json` (733 FIT, 82 TUNE, 272 HOLD; MIL 0.613827). Not a current P7 matched split benchmark; training population differs from P7.
- Replogle original file manifest: https://api.figshare.com/v2/articles/20029387 (K562 essential raw single-cell file 35773219, day 6; RPE1 essential raw single-cell file 35775606, day 7). The transfer changes cell line and collection context.


- Efficiency figure: exact `efficiency.hopfield.refit.n{426,852,1277,1703}.*.pearson_delta` and `efficiency.inference_cell_cap.n{1,8,16,32,64}.*.pearson_delta` fields from the checked-in overnight scores (01MAJW0GMS0ECFF58WPMDE7PNS). The first refits Hopfield; the second changes the fixed teacher at inference only.

## Expanded systems appendix

| Claim | Source and scope |
|---|---|
| NNLS 12,288 cells 6.4511 s vs 0.4966 s; 3 repeats same RMSE | `experiments/rpe1_nnls_benchmarks/records/nnls-benchmarks.json`; exact retained native result records; CPU vs L4. |
| NMF times/objectives and exact K-means | `experiments/rpe1_benchmark_evidence/records/01MAKJ9D2MPTQDEMVH3G8GXQGH-results.json`; documented in `docs/CONTROL_STACK_BENCHMARK.md`; all ten exact Lean certificates passed, no global optimum claim. |
| OT 57.342 ms vs 17.116 ms, L1 difference 1.89e-9 | `experiments/rpe1_benchmark_evidence/records/01MAKHY4EJWXT1N01B5CFAM283-results.json`; same device and 60-step cost input. |
| Dense H5AD prior benchmark | Original [BAMI development result](https://chatgpt.com/c/6b121901-c538-83ea-9e83-a48f3d384253?messageId=fdb841f0-da7c-4b14-be2a-4d5ed150e19b), warm cache five trials, 1,024 cells x 8,563 genes, AnnData backed 84.94 ms, FastH5AD path 14.65 ms, stream 14.93 ms versus 438.17 ms original stream. Byte-identical; no native receipt for this historical timing located. Current slicing implementation `src/rico/data/fast_h5ad.py::_read_dense_rows_cols` and tests `tests/test_fast_h5ad_contract.py`. |
| GPU ridge | Current `src/rico/priors/supervised_family.py::fit_grouped` and native `src/rico/stages/priors/family.py::annotation_family`; 6,766×6,766 primal system compared analytically with 1,703×1,703 dual. Float64; current CPU-primal equivalence test `tests/test_supervised_family.py`; no matched CPU/GPU time located. Separate historical GPU process-information fit is not comparable. |
| Rational-expression compiler | VIPER commit `5eb7db1ae1e1237d89ab8f6f9102d25911c5d97e`, `evidence/portable-compiler/array-precision-20261217/{README.md,mac/results.md,linux/results.md}`. 200 arrays per host, 7,884,800 positions, independent exact rational oracle and one final rounding; finite synthetic expressions and matched input digests. Timing ordinary and tuned NumPy separately, warm only. |
| Formal CPU integration | VIPER commit `c0fbdbb92e555ecb25d5b7aab3ef6261cb0bd9b3`, `evidence/portable-compiler/certified-cpu-20261217/verification.md`: 339 Lean build jobs, 118 module kernel replay, axiom and generation checks, 156+20 integration/independent tests. No machine-code proof. |
| Lean replay speed | VIPER `evidence/portable-compiler/lean-replay-20261217/README.md` 130.84→58.57 s mean warm whole-check time, 120 modules; two matched sequential pairs, identical module coverage. |


## Final P7 adaptive checkpoint confirmation

Native VIPER run `01MAKQKXRBF52FJYGYQ6S8ZV0Z`, stage `p7_benchmark_tune`, metric `pearson_delta`, fields `tune` and `hold`; independent verification succeeded. Canonical seed 123465, best adjusted TUNE, minimum 8 passes, patience 5, maximum 32. Stopped after 21, selected pass 16; TUNE 0.6783373705917982 and HOLD 0.6345494203929269, with no HOLD outcomes during training. Checkpoint SHA f40caa9cca8f758cb4995fd5cb0c4b2cb4fa918c6707fcee3f8b0dcece6d890c and prediction SHA 1fbe55a6f34bb2876788bf2d0101c6da0ee32bb5f4c2bea092b8f6cdccf2d1e1 (see exact score artifact for authoritative digests).

- Matched exploratory process identity on the older fixed Family64+STRING112 backbone, seed 123465 only: grouped HOLD 0.6352490953850696 (native scorer `01MAKYHFM9E8F04RZK92FMQAXD`), identity 0.6362401123009341 (`01MAKZ592EYGAJR73E6CF5E6FK`), signed GO-CAM two-hop 0.6363579377223905 (`01MAKZ5MYDYMHSSZCVJTXXQSRP`). Exact per-arm receipts: `experiments/p7_process_ablation/evidence/{grouped,identity,causal}/scores.json`. All selected on raw TUNE and independently scored on adjusted HOLD; these are not the learned-G/P7 comparison.

- Native H5AD matched-compression check-in `01MAM101HS7HPDC0RY015HNE5D` (`experiments/h5ad_density_benchmark/evidence/results.json`, commit `7b445efc`): seven warm repeats on matched gzip chunks 1212×67, 1,024×8,563 contiguous float32 subset, identical numeric output hashes. Actual RICO nnz 42.947% dense fair AnnData slice 199.83 ms vs FastH5AD 199.73 ms; same values CSR 106.35 vs 136.91 ms. Synthetic 100% nnz 324.39/326.12 ms; masked 42.947% 251.68/246.11 ms. Artifact `results`, raw result SHA-256 d855c2a439639f8a25fa10f85692ea875ae565668d4448571390ad441e46d2d0; original timing stage `01MAM0WE29BH4M6E6X0BTF3GV0`. Layout-specific, no generalized 5.69× claim.

- Corrected learned-query process-state comparison, matched seed 123465, TUNE-selected pass 15 of 20 for all three arms: grouped TUNE 0.6768189748041753/HOLD 0.6344468100781524 (training run `01MAM0P03TXEV32G7KK0G1XEYS`); distinct TUNE 0.676583334829157/HOLD 0.6342506444783873 (`01MAM0MPNAMSVMDT8K7SN5T592`); distinct plus signed two-hop GO-CAM TUNE 0.676563092755335/HOLD 0.6342581485127949 (`01MAM0PJ3RTHS8MCPW6S0FP8DR`). Native independently verified HOLD scorer runs respectively `01MAM1J3KGDH7QH9C0SMQTMCAM`, `01MAM1JD7R20NV8X9FFG4XWQ90`, `01MAM1KE8N7Z3RTD1PV0QQ2Y3B`. All-process-zero TUNE differences (full minus zero): +0.00052436, +0.00052328, +0.00050677. Matched historical learned-query initialization and teacher. Single seed, no claim of a causal benefit or superiority; prior .634549420 reference kept.
