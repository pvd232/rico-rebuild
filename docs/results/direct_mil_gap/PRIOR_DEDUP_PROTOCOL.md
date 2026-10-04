# Biological-prior accounting and deduplication

This investigation starts from the pinned raw210-teacher candidate, not the original aligned-legacy model. Canonical TUNE/HOLD: 0.3675928515771432 / 0.5891691428751852. Paired three-seed means: 0.36682269852537114 / 0.589480016094868. Evaluation population is `historical_treated_current_controls_v1` throughout.

## What the source audit establishes

The current `PPI_Joung_source256` is the **repaired** source diffusion, not the degenerate historical operator. Producer: run 36109862564, source 1711d695b84430ebe933edbfb4b6a4d70c80bb51, Viper 5480fe7e3ebf4d84aac2de99defc6699068fb5b6c244a39dd48a180df926b8b7. Exact source SHA256: `6fc3527edf5d81f2d054a8d72c6be886e3c4244a207c4dcc8158a29eecae7421`.

The historical forward diffusion had only one active outgoing row; 2,054/2,057 rows were exactly restart-only. Sink was restart-only and ripple zero. The repair uses nonnegative row-normalized physical-PPI and absolute Joung response edges, beta 0.5, redistribution of empty-channel mass, and numerical self-loops only for dangling nodes. Gene-family homology supplies top-10 restarts when source/sink evidence is absent. PPR uses alpha 0.15 and 30 steps; compression is SVD256. The resulting source has 2,016 active rows and no restart-only rows. This mechanical repair retained the catalog mapping; `global_identifier_repair_applied` is false.

Thus this block is **PPI + external H1 overexpression-response evidence + family restarts**, not an independent K562 GRN. The current student uses its forward view only. Its PPI and family information overlap other paths. The matched earlier recovery experiment found mean HOLD 0.570549031 for repaired PPI and 0.570507288 for PPI+Joung, a difference of -0.000041758. Those absolute scores belong to that earlier stack/population, not the present root.

GO/PPI/ESM769 is plain concatenation of three row-normalized 256-D blocks plus sequence coverage. Splitting it into separately named blocks with the same penalty 0.75 leaves the design matrix and ridge penalty vector unchanged. No learned fusion is required by this block. The shared encoder, however, repeats GO/PPI alongside the composite and raw interaction features; RNA completion also depends on that shared encoder. Renaming alone does not deduplicate those paths.

## AlphaGenome provenance and limit

The raw prediction cache SHA256 is `e264975ae3d6ba58f276788a4b85d08019ef3894d16334ad9a7501c42cb297e3`. The exact archive member is `experiments/v1565_string_rescue_ag2057_rebuild/checkpoints/alphagenome_full2057/ALPHAGENOME_CIS_LOCAL_CACHE_V408_PERTS_FULL2057.npz` in HF dataset `pvd232/k562-gwps-raw`, revision `63d56222da2868c32a393a0cac813df6d44b116e`. Archive chunk012 SHA256 is `7de72a293fb0524546c6f642a5ef3e93b65caf42e7038f616cd1e2ac280aa6d7`.

The producing v1565 script and its diagnostics are present in the MANTRA source checkout. They combine 2,003 existing cache rows with 54 freshly fetched missing rows, producing 2,057 covered genes and 171,520 raw features. Inputs: human 16,384-bp TSS windows, ontology EFO:0002067, GENCODE TSS BED plus explicit aliases/supplemental coordinates. Modalities: ATAC, CHIP_HISTONE, CHIP_TF, CAGE, RNA_SEQ. `alphagenome_provider.py` calls the AlphaGenome API without an explicit model-revision argument. The exact cached values are pinned; this does **not** establish reproducibility against identical remote server weights, or complete generation receipts for the original 2,003 rows. No historical response-trained shared embedding is loaded by this reconstruction.

## Bounded first screen

All fits use FIT rows only. TUNE selects; there is no FIT+TUNE refit. New HOLD truth opens only after all prediction hashes and TUNE selection are frozen. Original teacher, Family64 similarity, response210 basis/targets/donors, decoder, controls/gene shift, scoring, student architecture/loss/epoch16 and seed123460 remain fixed. No numerical experiments run locally.

| Arm | Student descriptor change |
|---|---|
| Split composite accounting | Algebraic identity: label GO, PPI, ESM and availability separately; retain exact root predictions. |
| `drop_mixed_grn` | Remove only PPI/Joung source256 from the original grouped ridge; refit Family144 and student. |
| `dedup_no_ag` | Replace overlapping shared/composite/RNA/mixed-GRN paths with separate GO256, ESM256, HGNC RNA-family annotations, Reactome RNA annotations, and sequence availability. GO-subset RNA duplication and shared-model RNA imputation removed. Physical PPI enters only through the frozen interaction32 append. |
| `dedup_with_ag` | Same clean descriptor plus five separate AlphaGenome modalities, each compressed with FIT-only PCA32. No response-trained shared encoder. |

Both clean arms retain original block penalties (GO/ESM/coverage 0.75; HGNC/Reactome/AlphaGenome 0.5), ridge scale 20,000, FIT response210 supervision, deterministic exact PCA144 and the same frozen physical-PPI32 append. The cleanup arms change several upstream transforms jointly; their total effect is not attributed to one source. With/without AlphaGenome is a matched contrast. Candidate ranking is maximum canonical TUNE. A positive candidate is confirmed at paired seeds123461/123462 against the pinned root; no arbitrary minimum-improvement gate.

This first stage deduplicates the **student descriptor**. The separate Family64 similarity and teacher-conditioning branch remain fixed, and still carry historical source dependencies. They must be named explicitly in any eventual unified-stack claim.

## Graph follow-up boundary

The available TxPert source is pinned at `08d82eea86746b044cf7531f4ec8c5f60e1cb73f`. Its graph layer preserves edge-type provenance. A bounded follow-up will compare matched self-only, physical-PPI, and physical-PPI-plus-Joung channels using separately typed edges, without feeding the mixed diffusion back as node features. H1 Joung response edges will retain their experimental meaning and sign; they will not be called K562 causal regulatory edges. Any adaptation from the released architecture will be recorded. This is a follow-up hypothesis, not a completed result.

### Typed graph probe fixed before execution

The first screen selected the frozen reference. The graph follow-up uses `dedup_with_ag`, the better clean branch on TUNE, for all three graph variants. Four layers, hidden128, two heads, dropout0.1; output32 replaces physical interaction32. Fixed encoder checkpoints16 and48 each feed a matched epoch16 MIL student. Self-only, PPI, and PPI+signed-Joung branches share exactly the same initialization. Node features are external-feature-derived Family144; no learned gene-ID table. The auxiliary graph objective is FIT-standardized response210 MSE +0.2 correlation loss. No expander graph or auxiliary local GAT branch is used. Native torch aggregation and FIT-only BatchNorm replace upstream scatter/normalization. The graph retains 2,057 perturbation nodes and uses multi-hot provenance where endpoint pairs overlap. These are explicit adaptations, not a full TxPert reproduction. Maximum downstream TUNE determines selection before HOLD evaluation. No additional checkpoints or hyperparameters are searched.

### Unique-source learned fusion, fixed after the negative graph screen

The typed graph screen did not beat the frozen reference on TUNE. The final bounded probe preserves the current FIT response-neighbor learning objective while removing repeated source paths. Separate GO256, ESM256, HGNC RNA and Reactome RNA tokens enter exactly once; an otherwise matched arm adds the five raw AlphaGenome modalities. There is no composite, PPI token, mixed diffusion, RNA imputation, or raw-feature bypass. Missing modalities are explicitly masked. The same SharedEncoder layers, seed51, 180 FIT epochs, top96 response-neighbor target and losses are used. Its fused256 output alone feeds ridge response210 (penalty0.5, scale20000), exact FIT PCA144, and the fixed physical interaction32 append. Both students use seed123460 and epoch16. No hyperparameter sweep or HOLD selection is permitted. This is a targeted learned-fusion probe, not evidence that prior semantic overlap can be eliminated completely.

### Final source-attribution controls

To answer the specific mixed PPI/Joung question in the current stack, substitute same-run `ppi_only_src.npz` and `restart_only_src.npz` for only the mixed source256 block. All other original Family144 blocks, penalties, transforms downstream, append32 and student settings remain matched. Both input hashes must match the GRN recovery Viper snapshot. This distinguishes mixed-block removal from removing Joung while retaining PPI/restart information. These two inexpensive controls are separate from the new graph architecture. They use the same canonical TUNE selection and only a positive TUNE result qualifies for paired-seed confirmation.
