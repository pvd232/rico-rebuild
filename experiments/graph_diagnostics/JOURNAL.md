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
