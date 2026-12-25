# Frozen learned-G graph diagnosis

Three archived G checkpoints (seeds 123464–123466, selected epoch 16).
All interventions are inference-only on the same checkpoints. TUNE = 82
perturbations; HOLD deliberately untouched. No new training. Original native
runs: 01MAGV40GSBQW0C0PRG0WJ770P, 01MAGV47VZFY8S6WY1QESBKH9R,
01MAGV4DHWY23X4J7WEF8X9NFE. Exact staged manifest, native measurement
and checkpoint checksums are retained in the report.

Native diagnostic: 01MAMJMVVZ53VFGBQRFN9EJ6C4, stage g_graph_diagnostic,
metric g_graph_contribution_tune, report SHA256
b55befc4c7ef1864b870ca1adc03f580a8c14886950478bd6c08728f757b0fb1.
Run verified via api.verify_run. Compact replay output hashes independently
matched; all three graph-on archived donor distributions match exactly
(maximum total-variation drift zero). No checkpoint was downloaded to Mac.
Dedicated Singapore worker vp-gpu-1798133856-133114678059938 and its boot
disk released after compact checksums passed.

## What causes consistent harm?

Graph-on minus injection-zero: +.010192 overall; 31 helped +.033341,
20 harmed -.013941, 31 mixed +.002613. Harm excluding TREX2 -.009606.
Node count and imputation fraction are similar; harmed have lower graph
injection norm and lower donor distribution displacement. Published ABC,
contact and DHS/H3K27ac availability is not lower for harmed overall.
TREX2 is a distinct sparse-measurement outlier. No evidence for universal
missing prior evidence or oversized injection.

| Paired TUNE variant difference (on minus ablated) | Helped | Harmed |
|---|---:|---:|
| Whole graph: adjusted donor weighted mean observed response correlation | +.053721 | +.001181 |
| Whole graph: adjusted mixture correlation | +.033413 | -.014825 |
| Whole graph: decoder base correlation | +.032758 | -.013400 |
| Whole graph: final correlation | +.033341 | -.013941 |
| Region-to-gene only: adjusted donor weighted mean observed response correlation | +.011972 | -.012879 |
| Region-to-gene only: adjusted mixture correlation | +.013509 | -.008528 |
| Region-to-gene only: decoder base correlation | +.013519 | -.007940 |
| Region-to-gene only: final correlation | +.013850 | -.008239 |
| Region-to-gene only: adjusted effective donor count | +4.4593 | +8.4182 |

Donor quality is measured against actual held TUNE perturbation response
and measured FIT responses, not embedding cosine. The weighted mean of
individual donor correlations differs from correlation of their weighted
mixture. The region-to-gene relation moves .07085 adjusted probability mass
on harmed, from donor correlation .48567 to .40546; helped move .07833,
from .39221 to .49580. This places the major failure before the final
decoder correction. Removal improves 16/20 harmed across all seeds but
reduces performance overall; blanket removal is not justified. Excluding
TREX2, adjusted mean donor quality still drops -.012441.

| Query | Region-on minus region-off final | Adjusted donor quality | Adjusted mixture |
|---|---:|---:|---:|
| TREX2 | -.038136 | -.021195 | -.017835 |
| RRP1 | -.033880 | -.058674 | -.030316 |
| THG1L | -.038465 | -.122066 | -.032502 |
| DRAP1 | -.010835 | -.008811 | -.029089 |
| ILF3 | -.021247 | -.012418 | -.019721 |
| NELFB | -.004631 | +.003611 | -.005133 |
| TANGO6 | +.205314 | +.103370 | +.192490 |

The model's use of regional evidence can misalign measured response
neighborhoods; this does not prove particular biological edges false.
Correlation is not molecular causality; group definitions are retrospective
on the same TUNE effects. Bootstrap intervals condition on those cohorts.
Root top-16 proxy quality has weak rank association with graph effect
(.0824 donor and .0755 mixture). Region-omission LOPO prediction on these
82 queries (all seeds withheld together) failed: upstream-only -.000553,
learned-only -.000281, combined -.000314; post-hoc robust clipping +.000487
does not establish generalizable gating. A prospective intervention should
supervise region-specific donor retrieval alignment in FIT-held folds,
preserve useful regional messages and freeze selection before any HOLD use.

Full per-query and per-seed contrasts, all 11 relation-removal probes,
exact upstream region evidence and largest three added/removed donor
identities per comparison are in evidence/report.json and
evidence/upstream.json. Raw compact replay arrays are native inputs
retained in VIPER, not Git; no raw target arrays or checkpoints in Git.

Static scans of 559 active and 102 archived tracked Python files retained
in logs/graph_diagnostics_validation. Existing unrelated failures:
active Ruff 163, Pyrefly 326; archive Ruff 645, Pyrefly 668 (all exit 1).
No findings in the three new source modules or targeted test module;
targeted Ruff/Pyrefly pass and three tests pass.

## Proposed prospective test (not launched)

On FIT-only held-perturbation folds, compare the existing matched learned-G
training recipe with one branch-specific alignment auxiliary loss applied
to region-to-gene messages. Fix graph, other relation weights, identity
backbone, training budget, seeds and donor decoder; stop gradients to
other branches for this auxiliary objective. A donor target distribution
is built from observed response correlations between held FIT queries and
the remaining FIT memory, excluding the query itself. Compare otherwise
identical zero-weight control and a fixed preregistered auxiliary weight;
select any weight only using FIT folds. Primary outcome: paired change
in held-FIT Pearson delta. Mechanism outcomes: change in adjusted
donor mixture Pearson, weighted donor quality, effective donor count
and region-on relative to relation-off on the same checkpoint. Require
improvement without destroying baseline region benefits, with paired
seed consistency and uncertainty across held FIT perturbations; never
define new subgroups from the test results as a selection criterion.
TUNE is subsequent confirmation, HOLD remains sealed until model and
selection frozen. This is a hypothesis for testing, not evidence that
the intervention works.

### Prospective execution declaration (before any fold scores)

Source `563710fd0855626b408c3b97f49a1d3b777f407c`; canonical learned-G
backbone with fixed six-field process gain locked at zero in both arms,
not a claim of byte-identical historical G training. Auxiliary weight
0.1 versus 0; phenotype target softmax temperature 0.2, masked to exactly
the same visible FIT donors (self excluded), compared with reliability-
adjusted production donor probabilities. Add auxiliary gradients only to
both region-to-gene attention operators and their relation-10 gate rows;
all other parameters receive only the original loss gradient. Seeds
123464, 123465, 123466.

All 1,703 original FIT queries partition deterministically into three
outer folds of 568/568/567; 82 disjoint inner selection queries per fold
are drawn by a second outcome-blind name hash from the complement.
Development FIT counts 1053/1053/1054. The immutable name axis
`fit_fold_axis.json` and exact split digests in `fit_folds.py` verify
membership. Original TUNE/HOLD are prior-only context, their outcomes
not input to these fold runs. Refit basis, cell geometry, reliability,
observed donor responses, teacher, annotation normalization and loss
scale using development FIT only; outer prediction scoring is a separate
diagnostic stage after inner FIT-selected checkpoint is frozen. Each
query appears exactly once in outer scoring per seed. Normal 25 initial
teacher epochs, min8 / patience5 / max32 predictor passes.

Primary aggregate is paired outer-FIT Pearson delta over every original
FIT query, averaging matched seeds before perturbation bootstrap (20,000
draws, seed 123465). The treatment advances only if all three aggregate
seed differences are positive, pooled lower 95% paired bootstrap bound
is positive, and its mean region-on minus region-off remains positive.
Secondary donor quality, donor mixture, effective donors and decoder
base contributions are interpreted diagnostically, not used for
selection of new subgroups or tuning weights. If criterion fails,
retain zero auxiliary and report that the intervention did not pass;
no TUNE/HOLD-driven rescue. If it passes, refit the same fixed comparison
on full FIT, perform checkpoint selection on TUNE alone, and then score
sealed HOLD from the frozen predictions. No new fixed-weight search.

Leakage guard: synthetic responses on the actual ordered identity axis
with one outer response mutated leave the three selected FIT training
arrays and inner-selection target byte-identical; only its independent
outer target changes. All source/donor identities match, and the
recompiled graph has its FIT observation rows and values replaced.
This checks the producer and membership interfaces, not an expensive
second end-to-end refit.


## Prospective result: no advancement

All eighteen native training and independent outer-FIT scoring runs succeeded.
Native aggregate run `01MAN8J4BJ1C825VWX17VMVE3Q` verified; metric
`region_alignment_outer_fit_paired_delta`; aggregate report SHA256
`bb0ab8090b3fbcbaa9d26cef1c78b8bfdc26af006402b7d02d35f1c0bfeea104`.
The first two CPU-only aggregate terminal verification attempts rejected an
environment side effect from importing training modules; no model was
retrained, and the verified pure NumPy retry produced byte-identical results.

| Fold | Seed | Control outer FIT | Aligned outer FIT | Paired difference |
|---:|---:|---:|---:|---:|
| 0 | 123464 | 0.371344630 | 0.371336470 | -0.000008160 |
| 0 | 123465 | 0.368942997 | 0.368922384 | -0.000020613 |
| 0 | 123466 | 0.370310888 | 0.370307902 | -0.000002986 |
| 1 | 123464 | 0.367787583 | 0.367784544 | -0.000003039 |
| 1 | 123465 | 0.367727454 | 0.367728041 | +0.000000587 |
| 1 | 123466 | 0.366966724 | 0.366964118 | -0.000002606 |
| 2 | 123464 | 0.362880589 | 0.362958113 | +0.000077525 |
| 2 | 123465 | 0.363132033 | 0.363144323 | +0.000012290 |
| 2 | 123466 | 0.363285903 | 0.363341533 | +0.000055629 |


Pooled across every outer FIT perturbation and all three seeds: **0.366933228
to 0.366945276**, change **+0.0000120483**, conditional paired perturbation
bootstrap 95% interval **[-0.0000335532, +0.0000597528]**. Seed differences
+0.0000220760, -0.0000025875, +0.0000166562. The primary endpoint failed
both the positive-each-seed requirement and interval lower-bound criterion;
retain zero auxiliary. Original TUNE and HOLD are **not evaluated** for
this intervention, as preregistered.

| Secondary OUTER-FIT measurement | Control | Aligned | Change |
|---|---:|---:|---:|
| Adjusted donor weighted mean observed response Pearson | .216791506 | .216830112 | +.000038606 |
| Adjusted donor mixture Pearson | .359283751 | .359289156 | +.000005405 |
| Base decoder Pearson | .364993983 | .365005927 | +.000011944 |
| Effective adjusted donor count | 60.7093 | 60.6491 | -.0602 |
| Within-checkpoint region-on minus region-off final Pearson | .000505982 | .000504341 | -.000001641 |

Descriptive predetermined membership strata: published 733 FIT perturbations
.606245019 to .606264896; additional 970 FIT perturbations .186092462 to
.186098594. These account for the lower absolute all-FIT score than the
original paper TUNE/HOLD. Neither stratum was used for advancement.

All nine pairs matched teacher initialization, predictor initialization,
random stream at every observed pass, selected epoch and number of completed
passes. First-pass weighted auxiliary losses were .06914–.07496.
Worker-local selected-model comparison across the 18 region attention
vectors showed median relative L2 movement 35.8% (14.6–129.7%); projection
matrices median 4.38% (0.77–25.55%). Model parameter updates were real, but
the donor mixture and predictions were effectively unchanged. This specific
operator-only auxiliary is not supported; it does not disprove a different
representation-learning objective.

All training/outer-score run IDs, compact per-query evidence, branch weight
deltas, exact checkpoint SHA and remote CRC/generation proofs are retained in
the prospective evidence directory. No checkpoints or raw outcome arrays
were transferred to the Mac. Dedicated worker resource receipts and cloud
closure discovery outcomes are recorded separately.

### Retention and validation

All 18 selected model payloads independently verified at their immutable
private GCS content-addressed objects (SHA256, byte size, CRC32C and generation).
All 18 native outer-score reports, per-query diagnostics, terminal/attempt
metadata, metric verification/measurement records and paired parameter
comparisons retained in `prospective/evidence`; the verified native aggregate
authenticates the complete compact score packet. No original model
checkpoint or actual TUNE/HOLD target array transferred to the Mac.

Bounded native cloud save attempted on each dedicated completed worker; fully
discovered terminal snapshots 10/18 at release and 11/18 in independent
postflight from a fresh Mac artifact store with foreign-local access disabled.
The other seven full native cloud terminal closures remain unverified;
do not mistake exact remote checkpoint payload retention or local native
compact aggregate verification for full cloud closure. Exact missing terminal
identities in `prospective/evidence/retention_inventory.json` and
`cloud-postflight.json`. Release was not delayed indefinitely by unrelated
pending ontology/publication jobs.

30 focused tests passed. Full active/static reports: 572 active Python
files, Ruff 163 findings, Pyrefly 327; 102 archived Python files, Ruff
645, Pyrefly 668; all full scans exit 1 for unrelated existing findings,
no findings in changed modules/tests. Reports/file lists retained in
`logs/region_alignment_validation_final`.

All three dedicated Spot L4 workers, boot disks, and managed regional
NAT/router resources independently confirmed absent from GCP (last Zurich
router 404 at 2026-12-25 00:17:35Z). Exact release and cleanup receipts
retained per fold. No further training, scoring on original TUNE/HOLD,
or allocation performed.

### FIT strata: response strength, donor support and measured repeatability

Native CPU diagnostic `01MANASZY2W4QSMGM0FS8Z2FZ3` verified, report
`prospective/fit_strata_diagnostic.json` SHA-256
`e7ca83ef126e25f694f4b2e9033bdf381b3845a1970f3002a1290514edaf2231`.
Only original FIT outcomes from the three previously frozen outer folds were
used; neither original TUNE nor HOLD outcomes were accessed. Seed-averaged
query medians for published733 versus additional970: centered target RMS
.064538/.036203, best measured development-FIT donor Pearson .664299/.210152,
actual model .641252/.154617, adjusted donor mixture .626429/.151182, effective
donors 12.50382/32.24773. The best donor uses outcome information solely as a
descriptive oracle; it is not an attainable bound on all predictors.

On the exact original FIT-only OT-residual cell artifact (239,844 × 5,000;
SHA-256 2ae8ba5a28f9938450cbd967f4f42bd6e5075341735c3d7eb24437f03ce44175),
five disjoint random split-half replicates, averaged per perturbation, give
median Pearson .538099/.094854 at all available cells, .177798/.019675 at
20 cells, .295955/.034865 at 40, and .448230/.055119 at 80. Eligible counts
are 733/970, 733/934, 712/861, and 576/660 respectively. Median cell count
132/110.5; cell count–score rank correlation .143, but all-cell repeatability–
score correlation .813. This measures reproducibility of OT residuals, not
independent repeatability of the global-control target. At the same centered
RMS .04–.05 the two strata still differ in mean score .500/.203 and oracle
.539/.254; equal 40-cell repeatability .1–.3 likewise .499/.330 and .558/.397.
Thus count, response strength and repeatability alone do not explain the gap.

The existing mean-normalized batch reliability already measures projected
signal minus estimated sampling noise, and weights coefficient, alignment
and gene-correlation terms. The exact original full-FIT bank's raw training
reliability median is .967217/.697577 (normalized 1.224890/.883417); it ranks
almost identically to the new all-cell split-half measure (Spearman .967693
overall). Do not stack redundant weights. The existing separate off-basis
donor correction reliability median .134644/.050000 is distinct. See
`prospective/current_reliability_weights.json` for exact verified source
references and descriptive correlations using the full bank, not fold-specific
weights. A prospective test, if authorized, would apply the existing FIT-only
mean-normalized reliability to the currently unweighted direct reconstruction
and masked proxy losses while leaving existing losses, retrieval correction,
architecture and matched fold protocol unchanged. No retraining or additional
TUNE/HOLD evaluation was performed.

Private compact recovery snapshot f0fe552304ec5f2f63c787ff069354d5119fbf0d54f2c632c1a75e55b8b41581
contains verified report, source, receipt, and incremental Git bundle;
each byte independently re-read from the approved private publication target
with foreign-local access disabled. This compact recovery does not claim an
entire native dependency closure was republished.
