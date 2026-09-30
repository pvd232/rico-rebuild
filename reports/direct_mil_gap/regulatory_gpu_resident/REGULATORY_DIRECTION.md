# FIT directional regulatory screen — 2026-09-30

The current TF→region→gene topology carries a small, heterogeneous association
with measured downstream response magnitude. This supports a limited prototype;
it does not establish causal validity, generalization, or the usefulness of the
current response-embedding architecture.

The successful script completed in **4.135 seconds**, under a 90-second process
timeout. An initial attempt stopped on a float32/float64 mismatch; the corrected
script explicitly uses float32. No training or checkpoint changes occurred.

## Protocol

`tools/probe_regulatory_direction.py` uses only FIT data and pinned regulatory
assets. It joins the existing occupancy and cis topology to form unsigned
regulator→gene reachability. Exact, unambiguous Ensembl→HGNC mapping joins output
genes to graph genes; no aliases are guessed.

For each eligible regulator's own perturbation, compare the absolute measured
response of linked genes with unlinked genes matched on incoming regulator degree
and mean FIT control expression quartiles. Convert each gene's absolute response
to its percentile among the 1,655 non-occupancy-regulator FIT perturbations. This
controls for genes that respond strongly to many perturbations. All occupancy
regulators are excluded from outcome genes, preventing directly silenced genes
from biasing either observed or shuffled comparisons. Regulators receive equal
weight; each requires at least three linked outcomes with matched controls.

The primary null shuffles perturbation identities among the 48 eligible regulators
8,192 times, leaving graph target sets fixed. A separate regulator bootstrap gives
a descriptive interval for mean linked-versus-unlinked enrichment. These address
different questions, so their intervals and p-values need not agree. Both depend
on imperfect independence/exchangeability assumptions and are exploratory.

## Coverage and results

Of 55 occupancy regulators, 48 are in FIT (48/1,703 = 2.82%). Of 5,000 measured
output genes, 785 map to graph nodes; 736 remain in the reachable non-regulator
outcome universe. The screen includes 5,605 usable regulator–target pairs, with
regulator-level aggregation rather than treating pairs as independent replicates.

| Metric | Matched-control response (primary) | Historical/global-control sensitivity |
|---|---:|---:|
| Linked-minus-matched-unlinked mean, percentile points | +0.818 | +0.651 |
| Regulator-bootstrap 95% interval, percentile points | −0.202 to +1.902 | −0.346 to +1.686 |
| Regulators with positive enrichment | 23/48 | 23/48 |
| Excess over shuffled-identity mean, percentile points | +0.823 | +0.646 |
| One-sided identity-permutation p-value | 0.0375 | 0.0801 |

The weak primary identity-specific signal is less convincing under the alternative
control frame, and the regulator-bootstrap intervals include zero. These results
do not warrant declaring the topology useful across regulators. They also do not
show that regulatory biology is irrelevant. Edges are candidate, unsigned links;
the test ignores evidence strengths, indirect paths, and response timing.

## Decision

Keep the heterogeneous baseline as the reference (TUNE 0.66250776, HOLD 0.61885272,
previously measured; neither split was evaluated or used in this screen).

Gain constraints address amplification but cannot resolve the unsupported
interpretation of a whole-transcriptome knockout-response embedding as a gene
activity state. The next candidate should represent activity under a specified
perturbation: apply the intervention at its source, use evidence to parameterize
directed effects, and predict downstream gene responses. Regions can mediate edge
weights without supplying an independent additive response vector.

Start with a small, sparse linear activity model on the supported subset, keeping
the existing backbone frozen. Use a shared, strongly regularized edge model rather
than unconstrained per-edge coefficients that cannot generalize to unseen source
perturbations. Train against measured FIT response residuals and test by leaving
entire regulators out within FIT. Compare true edges with degree-preserving shuffled
edges and the disabled branch. This tests incremental predictive value before a
full training run. Any selected candidate still requires paired TUNE/HOLD reporting;
repeatedly inspected HOLD must not become a tuning target.

The causal interpretation requires explicit structural assumptions and appropriate
intervention semantics. A static Bayesian network requires acyclicity; biological
feedback would require a dynamic or equilibrium formulation. This screen does not
identify such a model.

Raw results, per-regulator values, source paths, hashes, and seed are recorded in
`regulatory_direction.json`.
