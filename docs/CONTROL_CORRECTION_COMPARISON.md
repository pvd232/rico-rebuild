# Control correction comparison

This comparison removes mixed PPI/Joung diffusion from the control predictor
and measures the value of its expression correction. The saved OT-matched
responses, cell population, gene axes, main Family64 and other model priors
remain fixed. The retained models in `models/` still identify the verified
Joung-containing control branch until new model results are adopted.

The clean control Family64 fits annotation, physical PPI and CORUM features
against FIT control-response coordinates. The same Family64 supplies every
new correction arm. The original control branch remains the comparator for
the effect of removing mixed PPI/Joung evidence.

| Arm | Expression correction | MIL control conditioning |
|---|---|---|
| Distribution | Cluster probabilities decoded to control coordinates, followed by ridge | Clean distribution MLP |
| Direct ridge | Clean control Family64 directly predicts the matched-to-global correction | Same clean distribution MLP |
| Zero | Zero gene-expression correction | Same clean distribution MLP |

Direct ridge fits the difference between global-control response targets and
OT-matched response targets. That difference equals the matched-control mean
minus the global-control mean. FIT fits coefficients. MIL retains penalty 100;
Hopfield selects among its existing seven penalties using TUNE. Neither fit
reads HOLD outcomes.

The direct and zero arms test the correction while preserving control
conditioning. Removing MIL's entire control-conditioning branch requires a
separate ablation. Direct ridge also retains the supervised control Family64
fit; it tests bypassing clustering and the MLP for correction prediction.

Each new arm uses the retained MIL configuration with seed 123464 and Hopfield
configuration with seed 123457 for the initial comparison. TUNE selects model
checkpoints. HOLD scores are development measurements because HOLD has informed
earlier development. Each Hopfield arm then uses seeds 123458 and 123459 with
the same assembled inputs. The three-seed HOLD means compare correction arms.

Viper saves control fits, assembled model inputs, model checkpoints and
predictions under their producing runs. Independent confirmation and checkpoint
replay are required before replacing either current model pointer. Numerical
artifacts are reused when only downstream verification or reporting changes.

Source inputs: [clean control inputs](../configs/inputs/control_no_joung.json).
Saved control artifacts: [distribution, direct ridge and zero](../configs/inputs/control_corrections.json).
The [control fit](../experiments/model_control_no_joung_source_rebuild/runs/canonical/01M477TYXXA8175CCD9PSBWW8R/artifacts/fit_control_family64/metadata/control/family64.json)
uses 6,757 annotation columns, 128 physical-PPI coordinates and 128 CORUM
coordinates. Its complete run graph has passed cloud verification.
Model comparators: [current benchmark index](../benchmarks/current.json).
