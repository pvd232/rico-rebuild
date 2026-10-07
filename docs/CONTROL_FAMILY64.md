# Perturbation identity and control-state prediction

Main Family64 describes perturbation identity for both models. The separate
control Family64 supplies the features used to predict a perturbation's
control-state distribution. Both representations now learn from **the same
all-treated OT response target and the same FIT response frame**.

| Property | Main Family64 | Control Family64 |
|---|---|---|
| Annotation input | 6,757 binary HGNC, GO and UniProt columns | The same 6,757 columns |
| Additional input | None | PPI128 and CORUM128 |
| Total input width | 6,757 | 7,013 |
| Supervision | Original treated-cell mean minus all-treated OT anchor | The identical response matrix |
| Supervised rows | 1,703 FIT perturbations | The same FIT perturbations |
| Target coordinates | Response128 projected to 64 centered, whitened coordinates | The identical `family_target`; no separate projection |
| Input normalization | FIT column means and standard deviations, with the existing scale floor | The same rule, applied separately to each block |
| Ridge penalty | 100,000 × 1.0 for annotations | 100,000 × 1.0 for annotations/CORUM; × 0.125 for PPI |
| Output normalization | Standardize predictions using FIT moments | The same rule, with moments from its own predictions |
| Final scale | 1.0 | 1.4 |
| Consumers | MIL teacher, student and proxies; Hopfield queries | Control-cluster prediction MLP; MIL conditioning |

The PPI/CORUM blocks, their penalties and the final scale remain different.
Sharing a target frame does not make the fitted features numerically identical:
the two ridge fits use different inputs and their own output-normalization
moments. Main Family64 is not substituted into the control MLP.

The control MLP predicts probabilities over 64 existing clusters of observed
control-program coordinates. This response-target repair preserves those
cluster labels, per-cell targets, decoder and the QC-selected cells that defined
them. It refits the biological coordinates and MLP weights. OT continues to use
all original FIT/TUNE treated cells and 10,576 QC-selected control donors.

MIL receives the predicted distribution as conditioning. The added expression
shift remains zero. Hopfield consumes only that zero shift and therefore keeps
its existing weights and predictions when the control representation changes.

Sources: [shared response geometry](../src/rico/domain/response_geometry.py),
[main Family64](../src/rico/stages/priors/family.py),
[control Family64](../src/rico/priors/control.py),
[ridge fitting](../src/rico/priors/supervised_family.py),
[control-cluster prediction](../src/rico/domain/ctrl19_holdout.py),
[MIL conditioning](../src/rico/domain/mil/inputs.py),
[Hopfield inputs](../src/rico/stages/hopfield/sources.py).
