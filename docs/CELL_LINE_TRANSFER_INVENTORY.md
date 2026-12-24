# K562 → RPE1 transfer: input inventory

2026-12-23. Scope: the frozen G → Hopfield experiment in `paper/evidence/overnight/sources/transfer.md` (encoder source `7edde8ee`), and the source reconstruction needed for an RPE1-native model. This is an inventory and experimental design, not a result.

## Original observation source

Replogle and Weissman (2022), [Figshare+ v1](https://doi.org/10.25452/figshare.plus.20029387.v1), [publisher file metadata](https://api.figshare.com/v2/articles/20029387).

| Screen | File | Bytes | Publisher MD5 |
|---|---|---:|---|
| K562 essential, day 6 | `K562_essential_raw_singlecell_01.h5ad` (35773219) | 10,661,879,995 | `4f1122ce1c7f13299a68df6459a266d3` |
| RPE1 essential, day 7 | `rpe1_raw_singlecell_01.h5ad` (35775606) | 8,700,873,216 | `6a2a9d0d2bf4ec147f4d1104043b268c` |

RPE1 download: https://ndownloader.figshare.com/files/35775606. Use raw single-cell counts, not scPerturb, raw pseudobulk, or Z-normalized data. The K562 internal `gwps` name is misleading: the actual pinned bytes are the essential-scale screen. Compute SHA-256 and verify byte count and publisher MD5 before adopting the download. RPE1 counts, axes, perturbation coverage, and controls must be inspected rather than inferred from K562. Acquisition run: `01MAJWMV7M21VX42FMS48P7QXP` (succeeded, 2026-12-23 21:12:47 ET). Verified native receipt and registered local output: 8,700,873,216 bytes; MD5 `6a2a9d0d2bf4ec147f4d1104043b268c` matches Figshare; SHA-256 `9b05ef1f81526216fa008d677e9e0d03dce9a2f7a95499a4fb81e505e9d88ef1` matches VIPER. No duplicate cloud or local copy was made.

### Backed metadata audit (before QC)

- 247,914 cells × 8,749 expression genes: 236,429 perturbed cells and 11,485 non-targeting controls, across 56 GEM groups; every group has controls.
- 2,393 non-control perturbation labels; 2,390 distinct valid Ensembl gene IDs. Three labels have missing Ensembl IDs in the source: PRSS50, RBM14-RBM4 and NEDD8-MDP1; resolve explicitly rather than discard or guess.
- Against the existing 2,057-gene K562 STRING112 catalog, 2,048 RPE1 target labels match by exact Ensembl ID. Unique symbol/alias matching alone yields 2,055 labels; adjudicate differences before declaring common coverage. Exact-ID coverage is 85.58% of RPE1 non-control labels, 99.56% of the K562 catalog. These are catalog overlaps, not confirmed checkpoint feature coverage.
- Read-only target QC using the existing `calculate_cell_qc` on the verified raw file: 247,555 selected cells, 11,126 retained controls (359 controls excluded), all 236,429 treated cells retained. All 56 GEM groups remain represented (108–255 controls per group). QC selection was published through the existing VIPER `select_cells` stage, run `01MAJYBM2GC0J3JGTVZF2C06YJ` (succeeded). The existing Seurat v3 control ranking also completed unmodified: 11,126 fitted controls, 8,636 eligible genes out of 8,749, 2,000 selected, ordered panel SHA-256 `34f2d1b1fc0d04a0bce411fe46b81c13a568cd00cbfa0c3c1986601d52104ada`. The preflight was subsequently reproduced by the native control-panel stage; see the verified receipts below.
- Actual frozen graph feature archive, first source seed: exact Ensembl alignment through the source catalog covers 1,694/1,703 source FIT genes, 82/82 source TUNE genes and 272/272 source HOLD genes. These are source split counts, not the target split. The target partition and response bank remain unbuilt.

## 1. Shared human source data

Reuse the exact versioned source artifacts, not necessarily the compiled K562 tensors. The gene and region axes must be resolved for the target universe.

| Source | Existing use | RPE1 action |
|---|---|---|
| HGNC, Ensembl, UniProt | Canonical gene identifiers; 6,766 binary HGNC groups/GO/keyword features in the December transfer design | Resolve RPE1 genes by stable identifiers; preserve source feature semantics; extend the catalog without silently mapping ambiguous names. |
| GenePT | External text embeddings; FIT-fitted 64D PCA | Reuse raw gene embeddings; produce a source-frozen projection for weight transfer or an RPE1 FIT projection for a target-native model. |
| STRING v12.0 | Associations, top-four graph neighbors; 112D interaction features | Reuse raw human edges; align gene IDs; preserve source PCA columns and scale for frozen transfer. Refit on RPE1 FIT only for the native arm. |
| APID, BioGRID, IntAct, HuRI, Complex Portal, ComPPI, CORUM | Physical interaction and complex sources for the separate control predictor | Reuse human records; rebuild target coverage/compression. |
| DoRothEA / CollecTRI | Signed and unsigned regulator–target edges, forward and reverse message relations | Reuse curated human records; distinguish prior evidence from RPE1-confirmed activity. |
| DepMap 24Q4 | Across-cell-line coessentiality graph | Reuse pinned pan-cell-line data with declared policy; if target-independent prior is claimed, audit the RPE1 line's inclusion. |
| Reactome, MitoCarta, CORUM, Ensembl transcript-parent lookups | Process roles and memberships; separate process readout | Reuse memberships; recompute target FIT-dependent process support/grouping and the readout if training target MIL. |
| Genome coordinates, reference sequence | Region/promoter coordinate identity | Regenerate for the target gene universe from the same assembly/annotation release; no K562 coverage-mask assumption. |

GO-CAM, EpiFactors, and K562 eCLIP were acquired for the later process-graph expansion, not demonstrated active in the frozen G transfer parent. eCLIP is cell-line-specific if used. No exact `eSIG` input or independent eSIG consumer was found in the audited source. Do not add it without identifying its artifact. Historical protein/domain and other unused priors are not required merely because they exist in the repository.

## 2. Cell-line-specific regulatory evidence

Active G graph is a two-layer gene/region graph with eight gene relations and four regulatory relations: occupancy→region, region→regulator, region→gene, gene→region. The following are separate from the shared human graph.

| Source or feature | K562 implementation | RPE1 requirement |
|---|---|---|
| ABC enhancer–gene topology | ENCODE `ENCFF431MXT`; ABC.Score, distances, promoter flags, normalized DHS and H3K27ac and `hic_contact` | Source RPE1-specific enhancer links or derive compatible links using RPE1-matched data. Keep promoter fallback with an explicit unavailable flag. |
| cCRE | ENCODE `ENCFF286VQG`; interval overlap support | Source RPE1-specific support or declare shared registry vs line-specific support explicitly. Do not interpret K562 marks as RPE1 marks. |
| AlphaGenome predicted accessibility and binding | archived `region_profiles.npz`; `K562_metadata.json`; `K562_binding_mapping.json`; 317 channels (1 ATAC, 10 histone, 306 TF), element and context, 16 bins each | Resolve condition and assay metadata; verify available tracks and regulator identities; recompute region windows, profiles, occupancy, coverage, channel mapping. Existing code hardcodes names, digests, order and dimensions. |
| Regulatory gates | Occupancy thresholds on FIT regions, marks, element/context and per-edge features; measured vs prediction availability flags | Same semantics; source-frozen transform only if channel identities agree. For target native arm fit statistics with RPE1 FIT-linked regions and retain explicit missingness. |
| Contact | `hic_contact` and contact-present from published ABC edge table | RPE1 direct Hi-C exists: [ENCODE ENCSR846DUS](https://www.encodeproject.org/experiments/ENCSR846DUS/). Verify assembly, conditions, resolution and output format; use compatible contact definition. A separate raw 2D contact-map tensor is not consumed by this G checkpoint. |
| RNA | AlphaGenome RNA appears in older full-track experimental records; current `load_aligned_cache` loads only `atac`, `chip_histone`, `chip_tf`. Target expression observations used elsewhere are real Perturb-seq. | Do not require predicted RNA for faithful G reproduction. If added as a new modality, treat it as a separate ablation; use only unperturbed RPE1 conditioning. |

The archived AlphaGenome cache is K562-specific, not universal sequence annotation. Check [provider output metadata](https://www.alphagenomedocs.com/exploring_model_metadata.html) for exact RPE1 coverage. AlphaGenome 2 provides expression conditioning ([docs](https://www.alphagenomedocs.com/getting_started.html)); if used, only target control cells, and regenerate K562 with the same model version for a matched experiment. Do not assume v1 and v2 channels are numerically or semantically interchangeable. Missing chromatin modalities must be marked and reported, never backfilled from K562 as if observed in RPE1.

## 3. Cell-line-specific perturbation evidence and fitted artifacts

| Artifact | Required RPE1-native action |
|---|---|
| Raw atlas, cell QC, normalization, GEM groups | Same declared policy applied to RPE1; independent control QC and CP10K-log1p; preserve GEM identity. |
| Gene axes (`catalog`, `partitions`) | Rebuild canonical target perturbation identities; define FIT/TUNE/HOLD once independently of scores; lock the response axis using target training/control data. No K562 TxPert split, GEARS target panel, or 2,057-row assumption. |
| Control panel and bank | Select RPE1 control genes; fit target cNMF programs, correction covariates, coordinate transforms, control population, and matching. |
| `population_responses`, `cell_pool` | Construct RPE1 FIT/TUNE matched population residuals, control-anchored truth, and per-cell OT residuals. Use RPE1 controls for all comparisons. |
| `response_geometry`, `dictionary` | Fit target response bases, response scaling and donor coordinates using RPE1 FIT only. Never use K562 decoder for RPE1 predictions. |
| `family`, `control_components` | Family64 ridge weights are response-supervised, not cell-line-agnostic despite generic annotations. Freeze source Family64 for transfer; fit a separate RPE1 Family64 as target-native baseline. Control conditioning and correction require RPE1-specific fit; Hopfield uses zero additive shift in the prior comparison. |
| Graph `graph_values`, proxy responses, `roots`, templates | Graph initial gene states draw on measured K562 FIT responses or proxies (query excluded). Frozen source representation therefore contains source response information; keep these source-fixed for direct transfer. A target-conditioned graph needs new RPE1 graph values in compatible coordinates, proxy bank, neighborhoods and fitted transforms; it is a different experiment. |
| Hopfield `fit_data`, `queries`, `validation`, `keys`, `teacher`, `calibration` | New RPE1 response bank, basis, keys, teacher, training targets and loss calibration per arm. FIT-standardize transferred query vectors using only target FIT. Train fresh Hopfield with matched seed/budget. |
| `benchmark_split`, `benchmark_truth` | Lock RPE1 HOLD labels and isolated truth; evaluate only after protocol lock. Report source FIT/TUNE/excluded overlap explicitly. |

## 4. Two separate transfer questions

1. **Representation transfer (first):** frozen K562 Family64 vs frozen K562 G injection-off vs injection-on (source identities, transforms, graph/cell-line evidence and weights kept exactly as trained). Train a fresh RPE1 Hopfield with a target-only memory and teacher, three optimizer seeds crossed with three source graph parents. Evaluate a common, exactly aligned gene set across all arms. Report coverage and stratify RPE1 HOLD by K562 FIT exposure; genes absent from source query coverage are not silently substituted. Add a target FIT Family64 baseline to distinguish source-transfer gains from a simple native fit. Hold RPE1 TUNE/HOLD outside fitting and score all arms identically.
2. **Cell-line-conditioned graph adaptation (second):** rebuild RPE1-specific regulatory evidence and observation-derived graph inputs using explicit biological context. Reuse shared human raw priors, not arbitrary fitted transforms; any frozen weight transfer must preserve channel/coordinate meaning. Compare source-frozen features, target-conditioned features, and target-trained graph on matched target data, with source and missing-modality controls. These are not the same estimand as the first experiment.

The existing source requires exact gene-set equality (`source_inputs._rows`), fixed source FIT IDs, hardcoded K562 names/hashes, and an exact 317×16 profile shape. Do not weaken these guards: replace the implicit K562 assumption with declared dataset identity, gene axes, biological condition, source versions and fitted-statistics identity. Keep the existing K562 reproduction unchanged. Begin with acquisition and target coverage; no training has been launched.

## Code evidence

- `src/rico/plans/atlas_foundation.py`, `src/rico/config.py`, `src/rico/domain/identifiers.py`, `src/rico/plans/gene_panels.py`: K562 atlas, partition/catalog and GEARS response axis assumptions.
- `configs/priors/source_catalog.json`, `configs/inputs/regulatory_evidence_sources.json`, `configs/inputs/process_sources.json`, `configs/inputs/depmap_source.json`, `configs/inputs/genept_source.json`: source inventory.
- `src/rico/priors/regulatory_profiles.py`, `src/rico/priors/regulatory_evidence.py`, `tools/mil_regulatory_promoters.py`: condition-specific cache, exact coordinates, normalized DHS/H3K27ac, contact, cCRE, occupancy and normalization.
- `7edde8ee:src/rico/domain/mil/source_inputs.py`, `graph_encoder.py`, `src/rico/domain/regulatory_response_graph.py`: assembly, graph and query proxies. `docs/MODEL_INPUT_INVENTORY.md` and `docs/MODEL_INPUT_SEMANTICS.md` describe the older complete 21-input pipeline; the December transfer report records the actual frozen G extraction.


## 5. Cell-line slot implementation

`rico.plans.atlas_foundation.declare_atlas_pipeline(cell_line="rpe1")` selects the original Figshare file, verified source pin, and target slim-atlas metadata from the `CELL_LINES` registry of validated `CellLineConfig` records. The QC and CP10K-log1p implementations are unchanged. Existing K562 declarations retain their stage IDs and metadata policy; RPE1 additionally retains the measured GEM-group field.

Next, keep the same existing stage graph rather than introducing a separate RPE1 pipeline:
1. Bind the source identity resolver and reviewed exceptions to the selected atlas. The present K562 identity map requires exactly 2,057 targets and the K562-specific overrides. RPE1 has missing IDs and cannot pass these guards unchanged.
2. Use the existing control-panel ranking and cNMF stages, with the target raw/QC/slim artifacts. Replace the hardwired GEARS K562 response-axis input with a declared, target-compatible expression panel; lock the common response axis and target partitions before training.
3. Feed the selected panel, bank, and partition to the existing response-source and Hopfield stages. These already consume explicit artifacts rather than requiring K562 in the numerical kernels.
4. Bind the regulatory-source versions, condition, contact evidence, and channel mapping to the same cell-line context for the separately measured adapted graph. Preserve frozen K562 graph artifacts unmodified for the first transfer arm.

The atlas slot is implemented; the remaining items are the downstream source-resolution work, not implemented claims.

### Verified RPE1 preprocessing artifacts (2026-12-23)

Both existing native VIPER stages succeeded with the pinned RPE1 atlas and QC artifact, without copying the raw data or allocating a GPU. Independently streamed SHA-256 values matched the stage receipts, and both outputs are active registry bindings with output custody.

| Artifact | Native run | Bytes | SHA-256 |
|---|---|---:|---|
| Normalized slim atlas | `01MAJYF25X2HMMB8WHYA6V8F1C` | 2,131,622,590 | `2af675adc2370fbc5d710af78881fe73f37013afe92d4fb9e6f1533a066a72f1` |
| Control program gene panel | `01MAJYHY5B4MXXD6W0GN8T10EP` | 2,182,958 | `ad57e1bcabc391c13e2569e10383a5235922a6a52080ec60b408f2c00c235973` |

The normalized H5AD has 247,555 cells × 8,749 genes (`float32`), 11,126 non-targeting controls, and all 56 GEM groups with controls. The panel has 2,000 selected genes, fits 11,126 controls, and matches the preflight ordered gene digest exactly. Source commits: `ec9adba2` (CellLineConfig) and `f05f5036` (shared control panel). 33 focused tests passed; touched static checks are clean (unrelated repository-wide findings remain). No cNMF fit, target response bank, partition, or graph adaptation has been run yet.

### Control residuals and locked transfer partition (2026-12-23)

The existing control residual stage completed at 21:54 ET as native run
`01MAJZETZJ0Y1CKMQV64MCZXVT` (`build_control_residuals.residuals` and
`build_control_residuals.metadata`). It fits 11,126 controls × 2,000 genes,
using the same mitochondrial/IEG regression and nonnegative shift. Nine core
IEGs are present; FOS, FOSB and EGR2 are absent in this source axis.
The 81,035,781-byte NPZ SHA-256 is
`d71f1afe9fa33e760743c2d4d24808a26bffa876a360f97534671f9e161406ba`;
the metadata SHA-256 is
`68ac3187c796bef9896bfe79ee3c7f6ff600fdb6c3cb0223361bb7d0999d6a16`.
Both were independently checked against the successful receipt.

All three graph parents (123464–123466) have identical source split membership.
The exact-Ensembl-ID intersection with RPE1 is 2,048 perturbations. The
target split is independent of expression values and scores: sort those
Ensembl IDs by SHA-256 of the UTF-8 string `rico-rpe1-transfer-v1:<Ensembl ID>`;
assign the first 272 to HOLD, the next 82 to TUNE, and the remainder to FIT.
Map the IDs one-to-one to the target atlas labels. This is a new RPE1 split,
not a reused K562 split.

| RPE1 split | Perturbations | Cells | K562 FIT exposure | K562 TUNE | K562 HOLD |
|---|---:|---:|---:|---:|---:|
| FIT | 1,694 | 166,110 | 1,389 | 72 | 233 |
| TUNE | 82 | 7,024 | 70 | 2 | 10 |
| HOLD | 272 | 24,777 | 235 | 8 | 29 |

The existing native `build_perturbation_splits.perturbation_splits` stage
verified the partition in run `01MAJZMBEQ0S42GG3GG62KTPTG`, completed
21:56 ET. Output SHA-256
`d9d27a6a625330736df7803f14ee8ac261f8bdd74fc2c1ce467c58b85923a52f`
(27,015 bytes) matches the successful receipt. The preceding attempt
`01MAJZK1D6XEYJT4Q301B2Q9SD` failed startup-environment verification
because the stage imports Torch and was declared as NumPy; the corrected
Torch declaration produced byte-identical partition output.

For matched transfer, the original 5,000-gene K562 GEARS response-axis
metadata has the pinned ordered digest
`af345fc99eb0dadc0b5c714d690a6820dda014117a206800dd93bb82ff99800a`.
Exactly 4,113 genes occur in the RPE1 atlas; retain their original source
order, with expected digest
`3eb06e490a48693d2a161aa654ba777f4b41fb1b8a8792dd17d9f8a699bde217`.
This is verified metadata coverage only; no RPE1 response-panel artifact
has yet been produced. Do not read the source HOLD expression values to
select this panel. Keep the complete GEARS source-axis check and declare
the target intersection explicitly. The target cNMF and response stages
require CUDA; no running GPU was found at 21:54 ET.

Response-axis support is implemented in `12e97413`: the cell-line config
declares the expected intersection digest, the existing GEARS builder verifies
the complete source axis first and then the explicit target intersection, and
the separate response-panel stage consumes the previously fitted control panel.
The default K562 policy still rejects any missing benchmark gene. Targeted
panel, source-foundation and atlas tests: 34 passed. Entire active and archive
Ruff/Pyrefly reports are retained in `/tmp/rico-rpe1-response-validation`;
active 348 files (215 Ruff findings, 275 Pyrefly errors/39 warnings), archive
53 files (629 Ruff findings, 621 Pyrefly errors/73 warnings); all exit 1,
with no new findings in changed code. The four additional active files
compared with the previous inventory scan are pre-existing untracked KNN
cross-fit scripts. Two pre-existing Pyrefly findings in gene panel ranking
are unchanged.

The pinned reference archive re-acquisition attempt
`01MAJZT7TH0RSYE1RDNEAJN3FZ` failed at 21:59 ET: Dataverse redirected
to its service-status page, which returned 403. Its older VM receipt is
known, but its archive bytes are not registered locally and VM connectors
were unavailable. Retry only the original verified source; the target
panel has not been published.

### Verified RPE1 control-program bank (2026-12-23)

Native run `01MAK1X6FHZA3HF4NWJYZK05T8` succeeded at 22:37:39 ET on
the VP-provisioned NVIDIA L4 in asia-south1-a using RICO `25b118f1`,
VIPER `6119f2a7` and Torch 2.14.0 CUDA. The original raw/slim bytes
were restored to the worker with their original SHA-256 identities; all
three bank inputs passed native download-root verification. The existing
GPU-batched NMF and exact GPU consensus/Lean checker were used unchanged:
12 restarts of nominal rank 30, 500 completed iterations, ten consensus
initializations, 70% minimum restart coverage, seed 9. The resulting
bank retains 21 programs on the 2,000-gene axis for 11,126 control cells.
Mean reconstruction RMSE 0.3594091237, max 0.6041121483; measured
factorization/consensus elapsed 38.9032 s, peak allocation 391,627,264
bytes, exactly one GPU input transfer (89,008,000 bytes). The 21 stable
clusters met the minimum coverage; nine did not. These are target-control
fit diagnostics, not perturbation prediction or transfer scores.

| Native output | Bytes | SHA-256 |
|---|---:|---|
| `control_program_bank` | 3,790,821 | `a042fbe18c4ebf5d1b5bd4955aea5a070f33d58a053911377f1c3da7726c4645` |
| `control_program_bank_metadata` | 3,231 | `0f2d5f3c59791f324b55be6a2cdeba9853e5ac28c1e43a2fa7fcf7672e785c75` |

Original immutable run receipt, snapshot inventories and exact compact
outputs were preserved and independently verified in the Mac VIPER
store. Native catalog accepted one, rejected zero; query
`viper catalog results 01MAK1X6FHZA3HF4NWJYZK05T8 --details`.
No model checkpoints or raw atlas were downloaded from the GPU.
The next native control-state projection uses the same bank, normalized
atlas and locked RPE1 split; it requires no GEARS response panel.

### Verified RPE1 control-state projection (2026-12-23)

Native CUDA run `01MAK2D4FHEWC7GBW8414RAV9E` succeeded at 22:48:21 ET
on the same L4, using the RPE1 bank above and original slim/split
references. The normal projection stage processed 184,260 cells:
11,126 controls, 166,110 FIT, 7,024 TUNE, with zero HOLD rows.
All 2,000 control-program genes are aligned to the 21-component bank.

The existing float64 accelerated projected-gradient NNLS completed
1,500/1,500 iterations, converged at tolerance 1e-5, maximum coefficient
update 8.8817842e-15, maximum KKT violation 1.1149668e-6.
Mean reconstruction RMSE 0.3917258, max 0.7393318. Elapsed 155.9136 s,
peak CUDA allocation 4,089,787,392 bytes, one input transfer of
1,474,080,000 bytes. The cell-axis digest is
`baea86fd62f21548daf4cf84450b1b5db21ca24a8238b79897e8245fad7154ae`;
the ordered gene digest exactly matches the cNMF bank.

| Native output | Bytes | SHA-256 |
|---|---:|---|
| `control_state` | 10,753,686 | `25391e7658974ff19eeefe5cafaf0056e6e9fe67a02901014f562f7acb860a6d` |
| `control_state_metadata` | 1,939 | `3cdc12c559a152a0e5d0532b4bde11d23997836c3a5a353fd5f33f58f0ddd90a` |

Both compact artifacts and all new original native receipt snapshots
were independently verified and indexed on the Mac (one accepted,
zero rejected). Query
`viper catalog results 01MAK2D4FHEWC7GBW8414RAV9E --details`.
Response-population reconstruction awaits the pinned GEARS source
archive for the verified 4,113-gene response axis. No HOLD response
or transfer scores have been measured.

### Verified recovered-axis response panel (2026-12-24)

The original 5,000-ID reference was recovered from the metadata member
`genes.npy` of the retained K562 `experiments/gem_ot_variants_20261223/inputs/hold.npz`,
whose file SHA-256 is
`574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8`.
The exact 300,128-byte member SHA-256 is
`ff36d19d0e3ce4917512228628214f980e2398ac4c3147d9590dd1b20efb1d40`.
Only this metadata member was decoded; no HOLD expression values were read.
The ordered Ensembl digest matches the original GEARS pin
`af345fc99eb0dadc0b5c714d690a6820dda014117a206800dd93bb82ff99800a`.

The tracked reference `experiments/reference_axes/k562_gears_axis.json`
(115,416 bytes, SHA-256
`05d3d1b83c72d2530bf58f38d0d6d5ef8342e5618da1e79d53de58ca78b9aee9`)
is the native stage's explicitly declared metadata-only input.
The full GEARS ZIP was not recovered; original GEARS symbols and occurrence
counts are null, and the retained IEG annotations use the target atlas symbols.
The original archive-source mode still requires the strict download-rooted
reference input. The recovered-axis mode explicitly declares the external
metadata source and verifies the complete ordered digest and target intersection.

Native run `01MAK76JX2FBGK3TEGCQFT099Z` succeeded at 00:08:44 ET, producing
4,113 ordered RPE1 genes, including 1,086 control-panel genes and eight
atlas-annotated IEGs. The ordered intersection digest is
`3eb06e490a48693d2a161aa654ba777f4b41fb1b8a8792dd17d9f8a699bde217`.
The 873,646-byte panel SHA-256 is
`1d5af7d4671773596f1bbfe837aae7027ede4d28e9dda02a464dabf1eccaf8eb`.
The artifact was independently resolved and verified via VIPER, and appears
in `viper catalog results 01MAK76JX2FBGK3TEGCQFT099Z --details`.
Code and the isolated reference are committed locally at `e853ab6c`.
The 35 focused tests passed; complete active and archived Ruff/Pyrefly
reports are retained under `/tmp/rico-rpe1-recovered-axis-validation`.
All four repository-wide checks exit 1 on unchanged baseline counts (active:
348 files, 215 Ruff findings and 275 Pyrefly errors/39 warnings; archive:
53 files, 629 Ruff findings and 621 Pyrefly errors/73 warnings).

Next: response-population stage with the already-verified native RPE1
projection, control bank, and response panel. The alternate reference is
not a download root, so the RPE1 transfer's dependent stage declarations
must explicitly accept this verified external metadata ancestry without
relaxing the original K562 reconstruction's download-root policy.
No new GPU was created or target HOLD value inspected.

### Verified RPE1 response populations and geometry (2026-12-24)

On the single VP Spot L4 in asia-south1-b, original 64 native input snapshots
and 104 object identities were restored without refitting the preceding stages.
RICO source commit `f4cfe728` and VIPER `6119f2a7` were used with Torch
2.14.0+cu130. The new population/geometry plan consumes the sealed projection
and pinned recovered response axis. All 43 focused tests passed (eight
response-source tests passed again after the explicit-input test correction).
Full static reports at `/tmp/rico-rpe1-populations-validation` retain the
unchanged active/archive finding counts.

Run `01MAK8N6RC8WD5QVGKRX4WGCAX` succeeded at 00:37:58 ET.
Population execution took approximately 190.5 seconds and geometry
16.5 seconds. All 1,776 perturbation-local matched-OT fits converged
(maximum recorded final scaling update 0); the residual means are finite
and have shape 1,776 × 4,113 (1,694 FIT, 82 TUNE).
The MIL residual matrix has 166,110 FIT cells. The FIT-only response basis
is 4,113 × 128, trained on 1,694 FIT perturbations. No target HOLD rows or
scores were computed.

| Native output | Bytes | SHA-256 |
|---|---|---|
| `mil_cell_residuals` | 2,732,841,848 | `89183c316058ee9064c14ae1336b53f1c08c434be814583b24fa28fd971fd8e0` |
| `population_responses` | 82,304,035 | `0a719835064fe9176c44b93b70cbf5b1f77efd0fae7cefd747f66fedb6a17899` |
| `cell_pool` | 44,063,927 | `bc62849f7a5bc6106357f0aef5795e098da754c0badb02c29bc7da42651c4071` |
| `response_geometry` | 8,397,095 | `fa9a4a23bb8aa25b717cdbbfb316fb49f508b36f6778b0d411fb9c2abae25f9c` |

All eight original native run snapshots were published and independently
reverified in the existing private VP bucket
`gs://vp-7abedf2190d7f262fa7880e6b27ab921/viper/rpe1-transfer`,
workspace `pvd232/rico_rpe1_transfer`. The Mac independently matched every
cloud generation against the worker's verified SHA-256 generation proof and
registered the original native backings. The original worker's catalog
listed the successful run and all four exact output identities. The Mac
received only compact metadata, not response payloads or checkpoints;
a full local catalog index would require local materialization of the
2.73 GB residual file, so it was not automatically run. Use the verified
original artifact pointers in
`experiments/rpe1_response_geometry/records/output-pointers.json`.
The corresponding exact copy and generation proofs, eight inventories,
terminal reference, and compact numerical summary accompany those pointers.

Git stage check-ins: `57a90071` (populations) and `9b6280ab` (geometry and
terminal evidence). The preceding nine successful RPE1 stage manifests were
also checked in individually before launch. No unrelated working-tree
changes were committed or pushed.

The VP worker and boot disk were released after all eight snapshot copies
were durable (00:49 ET). The temporary managed NAT/router was automatically
removed; at 00:57 ET the exact instance, disk and router were absent.

### Native RPE1 cross-cell-line transfer (2026-12-24)

FIT-only target response dictionary 4,113 × 210 and coefficient bank 1,694 × 210, independently fitted for raw and adjusted response surfaces. Baseline dictionary run `01MAKFC2BBVQHQAW6EXJM30YJG`, adjusted `01MAKFF9349D1AE95EEJ0MTT5E`. Target-native Family64 run `01MAKG8MN59JPGJAYSGB8JA1AS`. The frozen K562 query representations use the exact HGNC-aligned source artifacts; RPE1 donor keys, teacher and decoder are target-fitted. All four pilot arms use the same raw-projection response surface, 50 updates, optimizer seed 123457, candidate k=1600, temperature .07; selection on TUNE only.

| Representation | Source parent | Optimizer seed | TUNE Pearson delta | HOLD | Native run |
|---|---:|---:|---:|---|---|
| graph_off | 123465 | 123457 | 0.593879 | Pending | `01MAKGC1X7N4W6G1D7GKY37A55` |
| graph_on | 123465 | 123457 | 0.596147 | Pending | `01MAKGHMJXH5969ASA89QNMZ6E` |
| source_family64 | — | 123457 | 0.583176 | Pending | `01MAKGPNH3BG44B7E0NKZ6T787` |
| target_family64 | — | 123457 | 0.587727 | Pending | `01MAKGV7PK2AT9FX6K8VE570C9` |
| graph_off | 123464 | 123457 | 0.593741 | Pending | `01MAKGZRVAX3G87RNR8FYPF8BA` |
| graph_on | 123464 | 123457 | 0.597244 | Pending | `01MAKH493ZJPRG7949ZRAG9K4S` |
| graph_off | 123466 | 123457 | 0.592582 | Pending | `01MAKH8VKN0NKX8BYEX039036S` |
| graph_on | 123466 | 123457 | 0.597657 | Pending | `01MAKHDDSWZR3TWEXH84Z7QV94` |

Across 3 matched frozen source-parent pairs, mean graph-on minus graph-off TUNE is +0.003615; 3/3 changes positive. The three completed pairs share the same target optimizer seed, so they are not independent optimizer replicates. The source graph ON pilot exceeds the independently target-fitted Family64 pilot by +0.008420. No target HOLD observations were loaded or scored; 235/272 target HOLD perturbations were K562 FIT-exposed and require stratification if scored later.

Verified native records: [transfer receipts](../experiments/rpe1_transfer_evidence/records/transfer-runs.json); [dictionary receipts](../experiments/rpe1_dictionary_evidence/records/dictionary-runs.json); [target ridge receipt](../experiments/rpe1_target_family_evidence/records/target-family.json). All model weights remain on private cloud storage; only compact receipts are local.

### Transfer lease completion

The approved two-hour lease allowed 11 complete fits; further fits were not started after the 25-minute reserve. Additional rows:

| Representation | Source parent | Optimizer seed | TUNE | HOLD | Run |
|---|---:|---:|---:|---|---|
| graph_off | 123464 | 123458 | 0.591174 | Pending | `01MAKHHYZ1Q3QMR0CQ9DTDWGW2` |
| graph_on | 123464 | 123458 | 0.594282 | Pending | `01MAKHP219RCMGQZ2HQV48G9SW` |
| graph_off | 123465 | 123458 | 0.592616 | Pending | `01MAKHT3BHE0QZBG0PX7C2CKKV` |

Four matched graph comparisons across three frozen source parents and two target optimizer seeds: OFF mean 0.592844, ON mean 0.596332, mean paired change +0.003488, 4/4 positive. The final unmatched OFF result is retained but excluded from paired means. This is an incomplete crossed design, not four independent biological replicates. All 242 original transfer snapshots and 14 source snapshots were independently verified against private cloud copy generations; [source closure](../experiments/rpe1_transfer_source_evidence/records/verified-copies.json).

The VP Spot L4 and boot disk were released at approximately 03:29 ET using the exact worker name; the temporary managed NAT router was independently confirmed absent at 03:35 ET. All successful fit and benchmark snapshot generations had been verified before release. No second worker was allocated.
