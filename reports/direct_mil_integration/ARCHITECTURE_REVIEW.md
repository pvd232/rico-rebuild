# Direct-MIL integration review

Review date: 2026-09-29. Repository: `pvd232/rico-rebuild`.

The integrated recipe is frozen as a verified go-forward candidate on this branch.
Its three independently trained teacher/student pairs have mean HOLD
**0.591728584013**, versus **0.589992022285** for the population/prior parent and
**0.588775995079** for the FiLM parent after common-truth rescoring. The canonical
checkpoint remains seed123460; no best-seed selection or ensemble is used.

This integration combines the pinned population/prior stream at
`8f06a253a875402e2ef944bfe4cd754436a62467` with the FiLM/graph/shared-metric
stream at `5a24c45d7fbe64a57beab8237066f71284a004f4`. New work lives on
`integration/direct-mil-unified-20260929`. The source freezes are preserved.

## What the source review established

Both frozen teachers take **64-dimensional response cells**, with 210-dimensional
coefficient supervision. The raw-210D cell-input experiment and its sampled-cell
normalization were not adopted by either receipt. They must not enter this merge
by shorthand.

The parent scores are not initially comparable. Fresh replay reproduced the
population/prior model at **0.590928870141 HOLD** and the FiLM model at its original
**0.579472949714 HOLD**. Rescoring the latter's unchanged predictions on the former's
historical-treated/current-control truth gives **0.589125570771**. Thus the
same-truth canonical gap is 0.001803299370, rather than 0.011455920427.

The teacher coefficient arrays and teacher decoders match exactly between the
parents. Their sampled cell-bag tensors differ by at most 0.000007629395; masks
match exactly. The integration explicitly uses the population/prior receipt's
archived bags rather than asserting byte equivalence.

## Integrated contract

| Component | Integrated choice |
|---|---|
| Response/evaluation populations | Historical treated cells and 10,576 current controls; fixed 5,000 genes and 1,427/357/273 FIT/TUNE/HOLD axes. |
| Non-interaction biological descriptor | FIT-response-supervised64 from gene families, CORUM and GO. No PPI block is embedded in this branch. |
| Interaction descriptor | Intact interaction-union PCA112, divided by its FIT scalar RMS. No residualization. |
| Privileged teacher inputs and targets | Archived current-QC FIT bags: 192 masked cells × response64. Old/current210 coefficient targets, their FIT moments, paired current decoder and matched-response gene targets. |
| Teacher architecture | Family64 + predicted Control64 FiLM before four-head cell self-attention and masked pooling; 128D key and 210D reconstruction head. |
| Teacher training | Fresh initialization; direct coefficient/gene reconstruction, leave-one-out retrieval, and full measured-response128 anchor fading from 1 to 0.1; 15 fixed epochs, then frozen. |
| Student response targets and donor values | Rebuilt210 coefficients from restored FIT treated cells, paired with the rebuilt decoder. No teacher-current coefficients enter the output memory. |
| Graph | Original spectral-PPI topology and edge weights; rebuild observed response64 seeds from rebuilt FIT coefficients and KNN proxies from the new non-interaction64. |
| GenePT | Original learned, zero-initialized64→64 addition on unknown graph nodes; observed nodes remain clamped. |
| Student | One normalized128D query from `[non-interaction64; interaction112; G64]`, width240. |
| Shared score | Learned biological176→64 projection, initialized `[I64,0]`, concatenated with response/query128; one shared192×192 metric and learned positive temperature. No separate additive family logit. |
| Student objective | Raw coefficient MSE +0.2 correlation loss + alignment1 + metric Gram penalty0.1 + training-only exact affine ridge readout0.1; biological projection anchor0.1/64. |
| Student regularization | Hide20% FIT donors consistently from retrieval, observed graph clamps and exact eligible top16 KNN. VarPro uses the ordinary full FIT graph, ridge0.01. |
| Optimization | Fixed32 student epochs; student rates1e-3/3e-4/1e-4 over epochs1–8/9–16/17–32; metric rate0.03×, temperature0.1×. Epoch16 is diagnostic only. |
| Gene-space readout | Retrieved coefficients × rebuilt decoder transpose + existing ridge10000 predicted control shift; response gain1. |

The teacher's current-QC response contract and the restored student/output contract
remain an explicit boundary inherited from the stronger parent. Unifying them is
a separate empirical change, not necessary to make these tensors consistent.

The control-state predictor remains the existing cluster model. FiLM consumes its
Control64 probabilities; the independent shift model consumes its deployed
control-state descriptor. No second control correction is added.

The interaction112 descriptor and the original spectral graph remain two distinct,
biologically overlapping PPI paths. PPI is removed from the non-interaction64
producer. This is not a claim that the complete stack has one PPI source or that
the two paths contain independent evidence.

## Bounded integration tests

All rows below use seed123460, fixed epoch32, identical output truth and the same
decoder/control readout. All changed neural modules are trained freshly on FIT.

| Integration | TUNE PD | HOLD PD |
|---|---:|---:|
| Direct substitution into F+C FiLM and Family64 shared metric | 0.366052123 | 0.589645087 |
| Also give interaction112 to the FiLM teacher | 0.366188046 | 0.588949859 |
| Give full biological176 to the shared scorer | 0.365980569 | 0.590714951 |
| Give full biological inputs to both teacher and scorer | 0.365921795 | 0.589866563 |

The scorer extension retains a **single unified score**. Its added biological
projection carries over the useful learned176→64 identity map without restoring
the former hand-weighted response-plus-family logit formula. Added PPI columns
start at zero; an initial loss-parity gate verifies that the extension preserves
the original starting function.

The teacher extension uses240 inputs ordered `[F64,C64,PPI112]`, with the added
112 columns initially zero in both conditioning maps. It reduced canonical HOLD
in both comparisons, so it is not the selected integration.

A two-choice readout check compared the parents' recorded gains1.0 and1.1 using
TUNE only. TUNE was0.365980569 at1.0 and0.365849303 at1.1. Gain1.0 is retained;
the selected HOLD remains0.590714951. No wider gain or shift-penalty sweep ran.

## Verification and production scope

Both parents replayed before new training. The new implementation checks donor
exclusion by poisoning withheld donor values, rebuilds the ordinary graph exactly,
checks active metric/message/text gradients, and checks that the frozen teacher
receives no student gradients and that its weights remain unchanged.

One initial attempt stopped before its first student update because teacher
training had left gradient buffers populated. The freeze now clears those
buffers explicitly. This prevents stale teacher gradients from entering global
gradient clipping. No predictions from that failed attempt are used.

The serving implementation is `rico.domain.unified_direct_mil`. It loads only
the student/metric weights, FIT keys and values, fixed query features/graphs,
decoder, control shifts and named axes. It needs no teacher, cell bags, auxiliary
decoder, experiment imports or query response labels. Fresh-process serving
replayed every canonical coefficient and gene prediction exactly; standalone
checks also cover query reordering and rejection of genes outside the catalog.

This is a serving package for the recorded perturbation catalog. A validated
feature-building service for arbitrary new genes is not included. There is one
active student and no prediction ensemble or checkpoint averaging.

HOLD has informed architecture development throughout both source streams and
this integration. It is a development benchmark, not an untouched final test.
Production promotion and any SOTA claim must be tied to the recorded multi-seed
results, not the best single seed or a comparison across truth contracts.

## Confirmation, decision and replay

| Teacher/student seed | TUNE PD | HOLD PD |
|---|---:|---:|
|123460, canonical|0.365980569335|0.590714951155|
|123461|0.366602376494|0.592138309249|
|123462|0.364310997807|0.592332491634|
|Mean|0.365631314545|0.591728584013|

The mean HOLD gain over the population/prior parent is **0.001736561728**.
Mean TUNE declines **0.000480830437**, from0.366112144982. The canonical checkpoint
is0.000213918986 below that parent's canonical HOLD; improvement is a recipe-level
mean and worst-seed result, not a claim that every checkpoint wins. The integrated
worst HOLD is0.590714951155 versus the parent's0.588098608267.

Seed panels differ: the population/prior parent varies three students with one
teacher; the FiLM parent crosses three teachers and two students; this integration
trains three independent teacher/student pairs. These are descriptive comparisons,
not a significance claim. All six frozen FiLM predictions were independently
hash-verified and rescored on the common truth.

All integrated confirmation runs completed successfully on `mantra-rico-l4`.
Every coefficient and gene-space prediction replayed with maximum error0.0,
including the experiment-independent serving check. Each run's complete output
was published and hash-verified in ViperCloud. GitHub run IDs are36519872777
(canonical plus component tests),36520189339 (seed123461),36520064531 (seed123462).

The authoritative receipt is
`configs/frozen_direct_mil_integrated_metric_prior_2026-09-29.json`.
The architecture branch's go-forward pointers now select that receipt. No
default-branch merge or external service deployment occurred. Parent receipts,
checkpoints and source branches remain available for rollback and comparison.

Canonical executed source: `7efc90f93e24d08bb0578e4de37da12fc65faffe`.
Canonical Viper snapshot:
`5be32388896c10fba81bca60a30fdab7b0ded1835dea7e11a7273bbfea3197be`.
Canonical full checkpoint SHA256:
`0ee2d993f3810a87521151d6ace3fdd9e49576721ed6057d5f5084d797628b1a`.

Restore the three-file serving bundle directly on an authorized GPU:

```bash
python tools/restore_direct_mil_integrated.py --out /path/to/integrated_bundle
```

Then inference uses only the standalone domain module:

```python
from pathlib import Path
from rico.domain.unified_direct_mil import load_bundle, predict_catalog

model, inputs, manifest = load_bundle(Path('/path/to/integrated_bundle'), 'cuda')
prediction = predict_catalog(model, inputs, 'hold')
gene_delta = prediction['gene_delta']
```

To reproduce one fresh canonical training run, after restoring the parent inputs:

```bash
python tools/direct_mil_integration_audit.py
python -m rico.experiments.direct_mil_integration run \
  --out NEW_DIRECTORY --seed 123460 --variant metric_prior
python tools/verify_direct_mil_serving.py --out NEW_DIRECTORY
```

These commands do not launch the ancestral nine-setting metric screen.
