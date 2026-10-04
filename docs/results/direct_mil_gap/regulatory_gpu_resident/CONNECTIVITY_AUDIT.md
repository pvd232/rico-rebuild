# Intervention connectivity audit — 2026-09-30

The audit found missing source mechanisms, not a shortage of gene-context
profiles. The expanded directed prior reaches measured outputs from 462/1,703
FIT interventions, 25/82 TUNE interventions, and 59/272 HOLD interventions.
These are candidate paths under the stated activity/complex model, not validated
K562 causal effects. The previous graph reached 107/6/10 using a different
one/two-transcriptional-edge rule. Under a comparable single terminal expression
edge, repaired transcriptional/AG evidence reaches 99/5/9 before signaling.

## Repairs and their actual contribution

- Restored 25 CollecTRI named TF complexes and 16,850 unique complex–target
  pairs. Their AP1/NFkB family expansions share evidence; do not count each
  expanded dimer as an independent experiment. Their member dependencies alone
  add zero newly covered perturbations.
- Repaired 35 globally unambiguous case-insensitive gene names, using the pinned
  HGNC catalog. Five curated records remain unresolved rather than guessed.
- Downloaded and pinned OmniPath's human core interaction snapshot. Retained
  69,102 unique, directed, referenced interactions with an unambiguous sign and
  consensus direction. Excluded 14,939 undirected/direction-conflicting records,
  1,337 sign-unknown/conflicting records, and 405 unmapped records.
- Preserved 577 additional named signaling complexes. Treating the source as
  single-gene-only would have discarded about 50,000 mapped complex records.
  Across transcriptional and signaling complexes, 2,258 component dependencies
  enter explicit complex nodes. Generic CORUM co-membership is not converted to
  activating or inhibiting gene–gene edges.

| Available paths | FIT | TUNE | HOLD |
|---|---:|---:|---:|
| Repaired terminal regulatory links | 99 | 5 | 9 |
| Plus named-complex dependencies | 99 | 5 | 9 |
| Plus up to one signaling step | 298 | 19 | 40 |
| Plus up to two signaling steps | 417 | 24 | 49 |
| Plus up to three signaling steps | 462 | 25 | 59 |

The 19,259-node graph carries protein-activity changes over zero to three
signaling steps, with member-to-complex aggregation before signaling or the
terminal expression link. Transcriptional/AG edges terminate at gene outputs;
RNA output is not recursively treated as a protein-activity change. Complex
activity uses a mean-member linearization. This is an explicit modeling
assumption, not evidence that every subunit is equally limiting or essential.
Signaling evidence is pan-human. AG binding remains unsigned. Source intervention
strength is still modeled as a unit decrease.

Official source documentation distinguishes the curated core from the
unreferenced extra datasets: https://r.omnipathdb.org/reference/omnipath-interactions.html.
Only the core dataset was requested. The API returns integrated source/sign
metadata; it does not establish K562 activity or isolate every sign assertion to
an individual resource. Raw compressed bytes, URL, retrieval time, and SHA-256
are retained in `connectivity/`.

## What remains missing

Of the 1,241 disconnected FIT interventions, 1,176 already have AG context and
537 belong to a known CORUM complex. There are 942 with no outgoing relation and
299 with outgoing relations but no terminal path within the permitted grammar
and depth. More propagation steps cannot help the 942 with no outgoing relation.

Pinned HGNC groups show the gap is concentrated in cellular machinery as well as
regulators. Groups overlap and must not be summed:

| Group | Disconnected FIT / all FIT in group |
|---|---:|
| Mitochondrial ribosomal proteins | 46 / 47 |
| L ribosomal proteins | 34 / 37 |
| S ribosomal proteins | 22 / 23 |
| Spliceosomal C complex | 23 / 26 |
| Spliceosomal P complex | 23 / 25 |
| SSU processome | 19 / 20 |
| Nucleoporins | 16 / 20 |
| Ribosome biogenesis factors | 16 / 18 |

This motivates explicit machinery/process activity states and supported
connections to expression, RNA processing, or downstream regulatory activity.
Simply labeling these genes as upstream TF regulators would encode the wrong
mechanism. Membership supplies a component-to-process hypothesis; it does not
supply that process's response targets, effect signs, context dependence, or
intervention efficacy. Unknown effects should remain learnable from FIT or
explicitly unknown, rather than fabricated as curated causal links.

## Capped joint comparison

Both arms start from the successful hetero epoch-16 model and saved Adam state.
They use the same six FIT minibatches, donor hiding, augmentation RNG, learning
rates, and trainable backbone/student/scorer. Activity features enter the shared
student input and retrieval predictor. There is no frozen backbone, baseline-
error target, or separate output correction head.

In both arms, the gene-Pearson term now uses deployed gain 2, shift ridge 100,
and temperature multiplier 0.975. Coefficient, reconstruction, metric, and
inherited teacher-alignment terms remain unchanged. The original readout loss is
logged as a diagnostic only. TUNE/HOLD are evaluated without optimization or
selection. A fixed 128-FIT-intervention monitor excludes each query's own donor.

| Model | FIT monitor PD | TUNE PD | HOLD PD |
|---|---:|---:|---:|
| Successful hetero checkpoint | 0.42228431 | 0.66250776 | 0.61885272 |
| Joint, real evidence, six updates | 0.42302174 | 0.66261097 | 0.61870880 |
| Joint, shuffled evidence, six updates | 0.42302088 | 0.66261140 | 0.61870877 |

Runtime was 49.65 seconds inside the script and 58.62 seconds including process
startup/transfer, under a 90-second process cap. Initial queries and losses match.
All shared groups receive finite nonzero gradients. Maximum total gradient norm
is about 0.194, below clipping threshold 5. Activity-input gradients are nonzero;
route gradients open after the first update.

The null preserves each node's directed, sign-specific degrees within endpoint
type and measured-target strata. Complex membership stays fixed. It does not
preserve weighted incoming strength or multi-step reachability: shuffled usable
coverage is 523/29/72 versus real 462/25/59. About 70% of signaling edges remain
unchanged after valid swaps, reflecting restrictive/dense structure. This is a
limited structural null, not a complete destruction of biological information.

## Why the tied scores do not answer the biological question

A checkpoint-only follow-up took 13.51 seconds internally, 22 seconds including
startup. Disabling the trained activity input changes TUNE by -4.50e-7 in the
enabled-minus-disabled direction and HOLD by +8.34e-8. Mean query L2 changes are
1.04e-5 and 3.55e-6, respectively. Median nonzero activity contribution to the
student input has L2 norm 6.62e-5. The branch remains nearly silent after six
updates from zero input weights.

Thus the short warm-start comparison is underpowered by construction. It cannot
establish that real evidence is helpful, harmful, or equivalent to shuffled
evidence. Most observed score movement is continuation of the existing model.
The current predictor also remains donor retrieval informed by activity features;
this experiment does not establish a fully identified causal response model.

Before another accuracy claim, calibrate activity inputs from FIT-only feature
statistics and establish a measurable, bounded effect in joint training. Preserve
signed and unsigned evidence semantics, check that route averaging does not
dilute most inputs into silence, and match usable-path coverage in the null.
Then use that informative comparison to decide whether to invest in the next
missing machinery/process layer. Do not respond to this pilot by scheduling a
longer run of the same ineffective initialization.

## Reproducibility

- Source/graph builder: `tools/expand_activity_connectivity.py`.
- Executed experiment scripts are pinned by commit `1d7ba73c` and the receipt
  hashes. A subsequent storage-only refactor caches the decoder and calibrated
  shifts on CUDA before forwards, eliminating repeated host transfers. This
  does not change the objective or restart training.
- CUDA sparse propagation and stratified null: `tools/directed_activity_features.py`.
- Joint comparison: `tools/probe_joint_regulatory_activity.py --paired --steps 6`.
- Checkpoint-only effect check: `tools/diagnose_activity_use.py`.
- Graph SHA-256: `e5706e3a06621f8b94fb6768da4db47031ce32f43f4b2b7203eba81f7607d782`.
- Raw source, graph, receipts, per-step losses/gradients, gap lists and effect
  diagnostics are in `connectivity/`.
- Build from the prior `20260930` graph and new `20260930_connectivity` directory.
  Decompress `omnipath_core.tsv.gz` to `omnipath_core.tsv` before rebuilding.
  No response values enter graph construction. The original successful model
  and all earlier checkpoints remain intact.
