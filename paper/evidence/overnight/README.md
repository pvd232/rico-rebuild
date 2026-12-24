# Overnight RICO paper evidence (December 22–23)

The source manifest maps every scalar to a compact original report or exact
member of a verified catalog artifact. The subsequent paper check-in merely
authenticates these files and recomputes selected scalar extractions and means.
It does not certify that a historical external training ran under VIPER or
re-execute its training. In the main paper, prefer stable semantic citation keys.

| Family | Evidence and scope |
|---|---|
| MIL vs Hopfield | `gpu01_scores.csv`, `transfer.md`, `mil_g_release.json`, `hopfield_fresh.json`, P7 selection; earlier loss/prior ablations labeled Dec 20; do not equate the full-model teacher comparison with the five-epoch student probe. |
| Representation transfer | `stage1_{tune,hold}.csv` and `transfer_{tune,hold}.csv`: frozen three G parents, linear and uniform kNN readouts, 3×3 Hopfield retraining pairs, paired perturbation results. Conditional five-fold KNN selection is separate from fixed K=32. |
| GEM-OT | Hard same-GEM **mean** versus unrestricted OT; Soft-GEM 9/12 completed (λ=0, .125, .25; .5 missing), fixed historical targets. |
| Learning efficiency | Fresh Hopfield FIT subset refits 426/852/1277/1703, 9/9/9/3 fits; conditional donor subsets separate. MIL original/repeated-mean nested P cap 1/8/16/32/64/all, realized FIT treated cell counts 1,703/13,609/27,114/53,492/101,730/239,844, 3 seeds. Fixed 27,200-cell breadth/depth probe is not a full-production MIL breadth curve. |
| Global control | Current P pooled global vs O unrestricted OT, plus original historical global-vs-OT comparison on 10,576 controls. Different cohorts/targets cannot be silently combined. |
| Matched controls | W restricts both treated and control to the same GEM and rewhitens using controls within each lane; it is not a fixed-global-whitening intervention. P/W/O retrain residual/geometry/memory while preserving globally centered FIT truth and historical TUNE/HOLD axes. Source files `gpu01_ot.py`, `gpu01_rebuild.py`, `gpu01_otrebuild.py`; per-gene paired effects included. |
| Target construction | Earlier 115 additional controls and original/rebuilt fixed-prediction rescoring are separately labeled historical; target change alone is not training improvement. |

The shared historical evaluation bank is 82 TUNE / 272 HOLD perturbations, 5,000 genes.
Target file SHA-256: TUNE `f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d`;
HOLD `574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8`.
HOLD has informed development; do not call it an untouched test set.

No full production MIL breadth-only retraining curve or Hopfield cell-depth
curve was found. Do not infer missing experiment cells.

## Use in the paper

The verified evidence-check-in is catalog run `01MAJW0GMS0ECFF58WPMDE7PNS`.
Its named metric is `reported_pearson_delta`. Each of 350 scalar fields
maps to its exact extraction or reduction in `manifest.json`. The
`citation_index.csv` lists these fields plus the original native same-GEM
and P7 metric citations; `scores.json` is a convenient derived view.
The paper's main `evidence/results.json` and `evidence/citations.toml`
include the collection and retain previous selections.

Example citation keys:

- `transfer.hopfield.graph.hold.pearson_delta`
- `efficiency.hopfield.refit.n426.hold.pearson_delta`
- `efficiency.mil.depth.n64.original.hold.pearson_delta`
- `control.matched.within_gem_ot.original.hold.pearson_delta`
- `control.soft_gem.lambda025.mean.hold.pearson_delta`
- `hopfield.loss_ablation.calibrated.hold.pearson_delta`

Use a key in `\vpcite{KEY}{.4f}` and `\viperitem{KEY}` as usual.
