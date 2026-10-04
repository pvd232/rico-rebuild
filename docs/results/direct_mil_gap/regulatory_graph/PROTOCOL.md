# Regulatory region graph pilot

This is the next stage after the neutral AG edge-profile experiment. It adds
region nodes and new occupancy/cis paths to the joint response graph. It does not
change the frozen production pointer or claim a standalone AG gain.

## Fixed comparison

- Parent code: `75a9d4a052d84f327a9afe6f2c9a004b3c0e57c8`.
- Reference: full joint hetero seed123460, TUNE 0.6625077597087649,
  HOLD 0.6188527202431726. Its three-student-seed HOLD mean is 0.6201434366568255.
- One fresh student seed123460, fixed teacher, 16 epochs, identical losses,
  optimizer multipliers, donor masking, population, split, and saved inference policy.
- Expanded split: 1703 FIT / 82 TUNE / 272 HOLD; historical treated population,
  current 5-MAD controls. HOLD remains a development set. No ensemble.
- No additional test suite, checkpoint replay, or calibration sweep.

## Data and semantics

ENCODE GRCh38 inputs: ABC ENCFF431MXT; K562 cCRE ENCFF286VQG; rE2G extended
ENCFF269DKY. Downloads are authenticated against ENCODE MD5, then assigned SHA256.
rE2G is saved separately as externally supervised evidence and is not used in
this first graph. ABC includes measured K562 Hi-C contact features, avoiding a
33.8-GB full-matrix download. Source metadata and filtered edge tables are retained.

Genes use the pinned HGNC axis of the existing 2057-node response graph. Regions
are shared genomic intervals, not duplicated once per target. Distal links use
published ABC assignments rather than nearest-gene assignments. Cache-centered
promoters retain the existing TSS convention; published alternative promoter/TSS
coordinates remain separate and offsets are reported.

Cached AG SHA256: e264975ae3d6ba58f276788a4b85d08019ef3894d16334ad9a7501c42cb297e3.
The original API version is unrecorded. No current metadata ordering is substituted.
Each region has 16 genomic bins, with 1 ATAC, 10 histone and 306 binding channels.
Pooling uses interval overlap. Each track is log1p standardized on FIT-linked,
AG-covered regions only; absent profiles have zeros plus explicit availability.

Occupancy candidates use each regulator's fixed 95th percentile of peak binding
over FIT-linked regions, established before response training. This is an
operational sparsification rule, not a p-value, validated binding call, regulatory
sign, or evidence that the cutoff is optimal. All 55 tracked gene-universe
regulators are eligible. Assay contexts are retained separately for occupancy gates.

## Architecture

Two joint layers combine 8 existing gene relations with occupancy, reverse
occupancy, cis regulation and reverse cis traversal. Region64 comes from separate
ATAC16->32, histone160->32, binding4896->32 and measured4->32 encoders, followed
by fusion129->64. LayerNorm and a FIT-response-derived initial scale control
magnitudes. Region64 is an evidence latent, not a response coordinate vector.

Occupancy51->32->1 and cis6->32->1 heads yield 2*sigmoid gates, initially exactly1.
Gates act after attention, so singleton messages can be attenuated. Relations
compete in each joint layer; no late residual correction is added to the old graph.
Named RNG preserves shared initialization and training streams. The inherited
zero graph-to-student projection preserves initial student logits. New relations
and region encoders start learning once that projection opens.

Observed responses, Family64 KNN16 fallback and GenePT seed only gene nodes.
Every query's own response and all withheld donors are excluded before any gene
seed is created, covering forward and reverse routes at both layers. Region inputs
contain external baseline regulatory evidence, never held-out perturbation responses.

## Diagnostics and limits

Log per-step parameter-group gradients, parameter norms, relative gradients and
clipping. At the first batch each epoch log modality inputs, region embeddings,
relation contributions, gates and update norms. Per-loss gradient probes at epochs
1/16 include retrieval/alignment cosines. Error profiles use FIT response-magnitude
quartiles and HGNC families. No automatic production promotion.

The first pilot uses cached AG only. Missing distal profiles are masked; measured
ABC evidence remains available there. New AG acquisition is blocked by absent API
credentials and is recorded in an explicit request manifest. This is a compound
topology/region-encoder pilot; it cannot establish isolated distal or AG benefit.
