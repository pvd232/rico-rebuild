# Control correction comparison

This comparison removes mixed PPI/Joung diffusion from the control predictor
and measures the value of its expression correction. The saved OT-matched
responses, cell population, gene axes, main Family64 and other model priors
remain fixed. The final models in `models/` use **zero correction**, selected
for both MIL and Hopfield. Earlier distribution models remain in archived
pointers for comparison.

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

## October 5 measured results

These measurements precede the adopted all-treated OT baseline. Current
checkpoints and scores are listed in [methods and results](ORIGINAL_SOURCE_MODELS.md).

| Correction | MIL HOLD, seed 123464 | Hopfield HOLD, mean of three seeds |
|---|---:|---:|
| Earlier mixed PPI/Joung control | 0.6235783446 | 0.6053337900 |
| Clean distribution | 0.6235700287 | 0.6053335418 |
| Clean direct ridge | 0.6234490338 | 0.6053432953 |
| Clean zero correction | 0.6241416640 | 0.6039023935 |

Direct ridge changes Hopfield's mean by 0.0000098 relative to the clean
distribution. Two seeds improve and one declines; the mean gain reflects mixed
per-seed effects. Zero correction lowers all three Hopfield HOLD scores.
MIL's zero-correction result is higher for one seed. Its independent confirmation
and cloud-checkpoint replay already passed. **Zero correction is the final
choice for both models**, as requested by the user. Learned control conditioning
is retained; only the added expression shift is zero. The scores above retain
their measured values; the choice includes the lower Hopfield mean.

The [twelve-run summary](../experiments/control_correction_comparison_20261005/comparison_summary.json)
contains per-seed scores and saved prediction hashes. The earlier distribution
models have independent confirmation and exact TUNE/HOLD replay. The October 5 MIL
zero model also has those existing checks. The three October 5 Hopfield zero runs
have successful candidate measurements and saved selection records. Their
saved checks cover candidate execution; independent confirmation and replay
remain outside that verification. Freezing the models ran neither
training nor replay.

The [input comparison](../experiments/control_correction_comparison_20261005/input_comparison.json)
found exact equality for all 4,099 MIL response tensors, all 26 non-control
dependency tensors, all seven Hopfield FIT tensors and both non-control query
tensors. Control features and shifts changed. The first Hopfield seed also
retained identical learned encoder weights after removing the mixed block.

The ablation removes both Joung and the PPI diffusion content in that mixed
block. It establishes the effect of removing the block. Isolating Joung requires
retaining the PPI diffusion content. All HOLD scores are development results.
