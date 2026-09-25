# Clean architecture sweep — execution entry point

The recovered asymmetric Hopfield remains the approved model: **canonical HOLD PD
0.5711695111111512; three-seed mean 0.5706092076082351**. This campaign does not
modify that checkpoint, its release tag, the clean MIL input artifacts, or MIL.
`FROZEN_MODEL.md` still describes the approved model, not an experimental replacement.

## Actual Actions runs

Primary campaign: **36155644456**, training commit
`c38724e05cc2cc8d528ee181d7a1925064e57c49`.
The data preparation, baseline replay and real-data model-path tests passed.
Model training has started; this is not a preflight-only workflow.

Coupled regulatory-decoder companion: **36156641817**, code commit
`cd24577d57c9193f7601ecfcf80c7bfe4ac3e1fe`.
It is a separate registered stage that reuses the same immutable prepared data.
It does not restart or replace the primary campaign.

Both run on the existing `rico-l4` runner. No new VM was purchased or created.
The research code is isolated in `src/rico/research/architecture_sweep/` on branch
`experiment/architecture-sweep-clean-v2-20260925`.

| Block | Configurations | Seeds | Fits |
|---|---:|---:|---:|
| Four representations × three decoders × two optimization recipes × three AlphaGenome levels | 72 | 3 | 216 |
| Sparse selectors, mechanisms and structural controls across three AlphaGenome levels | 72 | 3 | 216 |
| Objective-matched fixed-identity retrieval controls | 2 | 3 | 6 |
| Coupled single-factorization regulatory decoder and matched controls | 24 | 3 | 72 |
| Total | 170 | 3 | **510** |

The two primary workflows enforce complete denominators of 438 and 72 respectively.
These are planned fits, not a statement that all training has completed.

## What is implemented

The core representations are linear/PCA features, per-prior MLP fusion, a directed
regulatory graph encoder, and a heterogeneous relation-gated graph encoder. Each
is compared with donor retrieval, an unconstrained empirical decoder, and a signed,
masked regulator-to-gene decoder. The external graph has **18,455 gene nodes**, eight
relation channels, **994 named regulators**, and **6,273 signed TF-to-output edges**.
PPI/complex associations are not assigned invented regulatory signs. Curated signed
regulation is not relabeled as a K562-specific experimental assay.

Sparse arms retain the query root plus 8 or 16 context nodes, selected from a
65-slot candidate neighborhood. Selection occurs before induced-graph message
passing. Gumbel straight-through selection, policy-gradient RL selection, and
budget-matched fixed random contexts are separate models. Every candidate is
connected to its root by at least one actual retained relation. RL samples without
replacement and uses FIT response-loss advantage against a greedy rollout. TUNE/HOLD
never supply rewards. A selected RL checkpoint must have completed at least 100
policy-gradient updates after its 100-update differentiable warmup.

Other controls include learned edge attention, reversed regulatory message
directions, collapsed polarity channels, node-permuted graph context, free/soft/
shuffled readout signs, and optional use of the existing clean Family64 as a
trainable representation's residual input. Recurrent mechanisms use six finite
propagation steps; no biological time-course or solver-convergence claim is made.
The intervention-only variant supplies a negative root drive for eligible TFs;
non-TF activity initiation remains explicitly learned and unconstrained.

The companion prevents incomplete TF-target coverage from forcing all other genes
to the FIT mean. It uses **one activity vector and one decoder matrix**: named TF
activities with a signed, masked readout, plus 32 learned unconstrained programs.
All parameters are jointly trained in one network. There is no averaging of
checkpoints, separately trained experts, or model predictions. It includes a
capacity-matched empirical decoder, free/shuffled-sign controls, and Gumbel/RL
versions. Its unconstrained programs do not claim regulatory sign guarantees.

## AlphaGenome and clean-input alignment

The original AlphaGenome cache is SHA256
`e264975ae3d6ba58f276788a4b85d08019ef3894d16334ad9a7501c42cb297e3`.
It is the registered **2,057 × 171,520** gene/positional-track matrix, not the unrelated
tiled-window surrogate. Its track metadata identify K562 (`EFO:0002067`).

The sweep uses TF ChIP, ATAC, histone ChIP and RNA-seq predictions at three levels:
off, TF-only, and all four modalities. Original positional/strand information was
retained before the already verified FIT-only per-modality PCA. The off/TF/four-modality
arms have identical feature-block dimensions and parameter capacity; disabled
feature values and masks are zeroed. CAGE is not included in this four-modality test.
Missing context-gene features remain explicitly masked. These are predicted
functional-genomic features, not a signed regulatory network inferred by AlphaGenome.

The external feature/graph preparation was reused, but its old benchmark controls,
shift predictions, response-key block and source alignment were replaced with the
recovered **clean step-1500** artifacts. All split/gene axes were checked. The corrected
PPI and repaired GRN prior bytes remain pinned. The memory response block has the
recovered scale 0.2. The canonical MIL Family64 and response/control files are not rebuilt.

The supplied design's per-prior encoding, shared Perturbation Identity boundary,
and V2–V4 relation/context distinctions guide the implementation. This bounded
campaign uses cached FIT-only PCA for the external blocks; it is not the entire
raw-Identity/PCA/MLP Cartesian product from Addendum A.8. RL and mechanistic
response generation are the explicitly discussed RICO extensions, not methods
attributed to AdaPert or TxPert. The companion registration is a separate stage
after primary launch; it is not retroactively described as a pre-HOLD preregistration.

## Verified cloud storage and first completed work

The incumbent's **43 Viper Cloud files were checked again**, and the canonical
checkpoint and freeze manifest were downloaded and hash-verified. Its unchanged
snapshot is `c06f4305dd61f810f001de542b6d00b427b9c01745dc08d55e2a23e31a52445e`
in `pvd232/rico_rebuild`. All six incumbent predictions reproduced bit-for-bit.
See [the live cloud check](provenance/architecture_sweep_clean_v2/launch/incumbent_cloud_verified.json)
and [the baseline replay](provenance/architecture_sweep_clean_v2/launch/incumbent_replay.json).

Prepared clean campaign data are separately pinned at
`be3ed91a9627182f0e3d741ac49e56b43d196048265cc86ee85789f11f780acf`,
with tensor SHA256 `ba704df62ba7739a0ff74394b2dfedb3784b21fb35d93bb8ca0d0339f4cd7c47`.
The [data receipt](provenance/architecture_sweep_clean_v2/launch/prepared_receipt.json)
binds all sources, axes, modalities and preprocessing. The L4 real-data smoke tested
17 model paths with forward/backward execution, including sparse and RL gradients.
The companion code additionally passed 26 CPU structural tests on the same host.
These tests are not benchmark accuracy results.

The first completed primary shard trained **24 no-AlphaGenome canonical-seed models**,
independently replayed all 48 TUNE/HOLD predictions, and published its full outputs
to snapshot `399a1c85bba1c645a3dd5b72efd52451d3a80571e5dea2d6de0f9a9b4b34d579`.
Its TUNE-leading model at that point was heterogeneous retrieval, TUNE PD
**0.3285419143**, HOLD PD **0.5479326328**—below the protected incumbent. This is
only one early shard, not the final three-seed, AlphaGenome, sparse or RL comparison.

See [first-shard replay](provenance/architecture_sweep_clean_v2/launch/first_shard_verified.json),
[first-shard cloud files](provenance/architecture_sweep_clean_v2/launch/first_shard_cloud.ref.json),
and [timestamped partial scores](provenance/architecture_sweep_clean_v2/launch/progress_at_indexing.json).
The partial-score snapshot is not a live dashboard and must not be read as a final result.

## Selection, scoring and recovery

Each run records its source commit, exact configuration, input hash, learning curve,
selected checkpoint, identity matrix, prediction matrices, per-perturbation scores,
parameter count, memory and runtime. Checkpoint choice uses deployment-faithful TUNE.
Configuration rankings use mean TUNE over seeds 123457/123458/123459; canonical seed
123457 is not replaced based on HOLD. HOLD is scored only after saving each model's
checkpoint and predictions. It remains a repeatedly inspected developmental set.

Each complete shard is replayed in a fresh Python process and published to Viper
Cloud with file verification. New graph model replay is checked at declared numeric
tolerances (absolute 2e-6, relative 2e-5); bitwise parity is not falsely promised.
Metrics include HOLD/TUNE PD, MSE, Spearman, perturbation discrimination, amplitude,
TF/non-TF subsets, top-50 effect overlap/direction, and representation diagnostics.
Top-50 effects are not presented as statistically significant DEGs. Agreement with
training regulatory priors is a compliance check, not independent causal validation.

Failed shards retain completed results and checkpoints; rerunning a shard reuses
already completed configurations. Missing or unverified fits block a complete-campaign
result. No partial result can overwrite the approved model. Shard progress, failures,
model scores and output cloud references are available in Actions and the two named
run directories on the original L4. Aggregate jobs publish their full score tables.

## Subsequent verified launch progress

The first two canonical-seed core cohorts (AlphaGenome off and TF-only) completed: **48 fits, 96 independently replayed prediction matrices**, all published with verified cloud receipts. See [the dated cohort receipts](provenance/architecture_sweep_clean_v2/launch/verified_initial_cohorts.json). This still is not a completed three-seed comparison.

## Incumbent-matched follow-up and broader AG recovery

[Matched identity comparison and full-context AG source recovery](docs/experiments/hopfield_matched_txpert.md)
records Actions 36162331548 and 36164257929. This follow-up preserves the recovered
Hopfield KL/retrieval recipe, and separately recovers context-gene features from
archived 1Mb HF tracks. It does not alter the approved production model.
