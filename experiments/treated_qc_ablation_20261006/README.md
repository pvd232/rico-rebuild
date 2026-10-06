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
Excluded-cell projections are batched into blocks of 1,024 and saved separately.
GenePT, PPI112, process exposures, and regulatory features reuse their unchanged
1703-FIT inputs from the existing dataset assembly.

## Adoption

All-treated OT anchoring was adopted as the baseline on October 6.
The [current benchmark index](../../benchmarks/current.json) and model pointers
identify these completed results. Adoption reused saved checkpoints and scores;
it ran no training, replay or Viper confirmation. The comparison driver and
filtered-anchor shifting code have been removed. Future reconstruction uses the
[all-treated response builder](../../src/rico/domain/response_populations.py)
without a filtered-anchor dependency. Historical source paths and measured
comparison records retain their original identities.

## Results

| Model | Seed | Previous TUNE | All-treated TUNE | Previous HOLD | All-treated HOLD |
|---|---:|---:|---:|---:|---:|
| MIL | 123464 | 0.6644600245 | 0.6630993783 | 0.6241416640 | 0.6244887105 |
| Hopfield | 123457 | 0.6573173052 | 0.6510025445 | 0.6046831491 | 0.6029313668 |
| Hopfield | 123458 | 0.6522101846 | 0.6483377777 | 0.6023923605 | 0.6037712098 |
| Hopfield | 123459 | 0.6497356571 | 0.6527180546 | 0.6046316709 | 0.6077985963 |
| Hopfield mean | — | 0.6530877156 | 0.6506861256 | 0.6039023935 | 0.6048337243 |

MIL gains 0.000347 on HOLD; Hopfield gains 0.000931 in its three-seed mean.
Two Hopfield seeds improve and one declines. TUNE decreases for MIL and for
the Hopfield mean. These small, mixed changes do not establish a general
advantage for either treatment of cell QC.

OT uses 253,188 original FIT/TUNE treated cells, including 6,556 cells omitted
by the earlier QC filter, against the same 10,576 controls. Maximum anchor
change is 0.141496 in log1p-CP10K expression. Mean absolute response change is
0.000544. The [input comparison](input_comparison.json) confirms exact equality
of evaluation truth, perturbation order, and FIT cell identities.

MIL selects pass 6 and stops after pass 9. Hopfield selects epochs 40, 40, and
50 for seeds 123457–123459. Each model selects its checkpoint using TUNE.

The [comparison](comparison.json), [measured scores](results.json),
[runtime](runtime.json), and [artifact locations and hashes](artifact_index.json)
retain the experiment. Checkpoints and TUNE/HOLD predictions are also copied
locally under `artifacts/`; all 32 copied artifacts match their saved hashes.
Full numerical inputs remain on the persistent disk of the named VM.

[Quality reports](../../archive/quality/treated-qc-ablation-20261006/summary.json):
273 active Python files pass Ruff and Pyrefly with zero findings (exit 0).
Pyright and five affected tests pass locally and on the GPU machine.
The separate 48-file archive scans fail with the existing 629 Ruff and 528
Pyrefly findings (exit 1 for each). Formatting and targeted Ruff checks pass.
