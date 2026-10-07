# Readout calibration and verified inference bundles

The user-frozen baseline remains canonical TUNE0.366626606/HOLD0.590142128.
The final15-point readout grid selects a different calibration on TUNE, but it
reduces HOLD. The0.595 target is not reached. Both the unchanged baseline and
the calibrated candidate have self-contained, exactly replayed catalog bundles.
No baseline pointer was replaced and no service was deployed.

| Canonical model/readout | Response gain | Shift ridge | TUNE PD | HOLD PD |
|---|---:|---:|---:|---:|
| User-frozen C16 |1.0|10000|0.366626606|0.590142128|
| TUNE-selected calibration |0.9|1000|0.366918885|0.589563276|
| Highest observed HOLD in grid, not selected |1.0|100000|0.366495146|0.590201798|

The TUNE-selected calibration changes TUNE by+0.000292279 and HOLD by−0.000578852.
Even the descriptive best HOLD in the grid remains below0.595. We did not
replace the TUNE choice with that HOLD winner or expand the grid. The previously
user-frozen baseline remains independently available under its original policy.

The grid crosses gains0.8/0.9/1.0/1.1/1.2 with shift ridge1000/10000/100000.
Ridge fits only1427 FIT observed control states and matched/global-control
gene shifts, using the original unstandardized design and unpenalized intercept.
Inference uses unchanged predicted controls for all splits. The old ridge10000
coefficients and all shifts reproduce exactly before new calibration. All
selection files and predictions are frozen before scoring new HOLD outcomes.
[Protocol](BALANCED_FINISH_PROTOCOL.md).

## Portable catalog runtime

[Bundle receipt](../../../archive/configs/direct_mil_balanced304_inference_bundle_2026-09-29.json)
pins both bundles in Viper snapshot
`ca8fd82d035220aafeb96d753fe173628ed9cf6679c3bebd2fa3dd59d6dcd864`.
The complete verified result is33 files,200046945 bytes. Prefix
`experiments/direct_mil_press_graph/36555871364/`.

- `frozen_baseline_bundle/`: unchanged C16, gain1, shift10000;
  manifest SHA `f612ef50fb629b9bf1dd0f2b438ebefc6881f0d54dff880598a1ae51cce62f32`.
- `bundle/`: TUNE-selected calibration, gain0.9, shift1000;
  manifest SHA `7cfb60ef2af6ca1c8193e878ef2cee1bd3c196d0ea12be00408601ad31237eb6`.

Each contains a TorchScript graph/student, shared metric/scaling/temperature,
biological176, graph tensors, FIT teacher keys and donor responses, predicted
control20, gene decoder, shift ridge/state, gene/perturbation axes and source
provenance. Inference imports only PyTorch, NumPy and the standard library.
It recalculates predictions; response labels and saved output predictions are
not inference dependencies. FIT excludes the query donor.

After materializing a bundle, run:

```bash
python predict.py --split hold --out predictions.npz
```

The default bundle path is the runtime script's directory. Use `--bundle` to
point elsewhere. Canonical verification uses NVIDIA L4, Python3.13.15,
PyTorch2.14.0+cu130, NumPy2.5.3. Both bundles reproduce FIT/TUNE/HOLD arrays with
maximum error0 in a fresh process. Different hardware/runtime equivalence is
not established. Scope is the pinned2057-perturbation/5000-gene catalog, using
fixed upstream biological/control/graph outputs. Arbitrary new-gene feature
construction and a running production service are outside this package.

## Execution receipts

Initial readout attempts36555061930/36555237232 stopped before fitting because
four historical readout cache assets were absent, then because the Viper cache
root required creation. The assets were restored from their original pinned
snapshot and checked byte-for-byte. No source data or calibration settings
were changed to resolve these failures.

Run[36555503537](https://github.com/pvd232/rico-rebuild/actions/runs/36555503537)
completed calibration/export/verification. Packaging followup
[36555871364](https://github.com/pvd232/rico-rebuild/actions/runs/36555871364),
source `99b7220d509fd475f7b53b6dc13b9f5b66f13133`, additionally packages the
unchanged baseline. Its identical15-point results were checked against the
first completed run. All calibration scores, source checksums and both runtime
bundles passed replay; all published cloud files were verified.

See[continuation/seed results](BALANCED_VALIDATION_RESULTS.md),
[matched teacher–graph interaction](BALANCED_FACTORIAL_RESULTS.md), and
[coverage audit](INTEGRATION_COVERAGE_AUDIT.md). The original teacher-component
ablation sequence, restricted Family64+Control64 FiLM, original scorer-logit
preservation experiment and individual withholding/VarPro effects are not
retroactively established by this finishing pass.
