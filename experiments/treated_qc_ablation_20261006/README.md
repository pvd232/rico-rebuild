# Treated-cell QC and OT anchoring

This experiment matches all original FIT and TUNE treated cells to the existing
10,576 QC-selected controls. It tests whether excluding treated cells when
estimating OT control anchors improves response prediction.

The comparison uses the full 1,703 FIT / 82 TUNE / 272 HOLD split, MIL seed
123464, and Hopfield seeds 123457–123459. Model settings and the global-control
evaluation targets remain fixed. The comparator is the frozen zero-correction
model: [saved baseline scores](baseline.json).

The existing FIT cell residuals already use all original treated cells in OT,
then recenter them to anchors estimated from filtered cells. The experiment
replaces that centering constant with the all-treated anchor. TUNE anchors are
also computed from all original treated cells. No HOLD responses enter OT or
representation fitting.

The control program bank, control cells, and filtered cell population used to
train the separate control-distribution predictor remain fixed. Its response
coordinates and Family64 are refitted because the response basis and OT anchors
change. The added expression correction stays zero. The response basis, main
Family64, response dictionary, and final prediction models are refitted.

[Source paths](sources.json) identify the retained inputs on
`rico-source-l4-uswest4c`, in `us-west4-c`. Numerical outputs are saved under
`/home/machina/rico-treated-qc-20261006/experiments/treated_qc_ablation_20261006/artifacts/`.
Each completed OT group is saved separately and reused after an interruption.

Run directly, without Viper:

```sh
PYTHONPATH=src:. python tools/run_treated_qc_ablation.py \
  --sources experiments/treated_qc_ablation_20261006/sources.json \
  --output experiments/treated_qc_ablation_20261006
```

This is an exploratory ablation. It does not change the frozen benchmark or
model pointers. HOLD is a development comparison because earlier model choices
used these outcomes.
