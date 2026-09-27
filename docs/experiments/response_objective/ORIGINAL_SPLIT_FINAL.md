# Original-split replay, coefficient semantics and benchmark composition

## What the two coefficient sources mean

Let y_j be the donor's treated pseudobulk and m_j its OT-matched control
pseudobulk, both on the canonical5000-gene expression axis. The matched response
is v_j=y_j-m_j. `coefficient_targets_fit` encodes observed treated-minus-matched
cell residuals into the210 response-program coordinates and averages by donor.
`control_coefficients_fit` instead projects m_j itself into the centered response
decoder using ridge1e-3. Thus these represent change relative to a matched baseline
versus the matched baseline profile, not observed versus imputed versions of the
same target. OT provides an estimated comparison profile, not an experimentally
paired counterfactual. Both source types can be derived from observed FIT cells.
The210 coefficients are not the19/20D control-state coefficients or64 cluster
probabilities. R64 is a further FIT-fitted compression/normalization for retrieval;
the weighted donor values remain measured v_j across5000 genes.

Code: domain/response_coordinates.py::_fit_coordinates encodes cell residuals;
domain/response_targets.py::_read_coordinates aggregates observed coordinates;
_project_matched_control_coefficients projects matched-control means. Only the
observed-effect key source is retained in the new replay dataset. A toy example:
treated[3,3] minus matched[5,2] and treated[8,8] minus matched[10,7] both give
response[-2,+1], despite differing matched-control profiles. Projection into a
response-program basis does not turn a control profile into a perturbation effect.

## Exact cohort comparison

The original273-gene HOLD and released272-gene TEST share79 genes. Original-only
and released-only counts are194 and193; intersection/union is79/466=16.95%.
Approximately71% of either test membership changes. The fixed original-FIT
response-norm quartile thresholds are2.392509878,3.264032928,4.756279222.

| Descriptive cohort metric | Original HOLD | Released TEST |
|---|---:|---:|
| Perturbations |273|272|
| Weakest response bin |18 (6.6%)|15 (5.5%)|
| Second bin |50|53|
| Third bin |90|99|
| Strongest bin |115|105|
| Stronger half combined |205 (75.1%)|204 (75.0%)|
| Median global-response L2 norm |4.415909|4.227181|
| Canonical treated cells |44,659|44,958|
| Median cells per perturbation |141|140|

Both test cohorts are predominantly strong-effect; the released test is not
simply a strong-response subset of a mostly weak original test. A single fixed
mean predictor fitted on the456 genes shared by both TRAIN sets scores0.357163
on original HOLD and0.354609 on released TEST. This isolates composition for that
specific baseline, not for our learned model, and supplies no universal ordering
of test-set difficulty.

The same original-FIT cutoffs give original TUNE47.6% in the stronger half versus
released VAL75.6%. Validation population changes more than these test strength
histograms. Removing five vocabulary genes before rerunning GEARS seed1 explains
the membership reshuffle, as verified in GEARS_SPLITS.md. It is not a one-gene
change to an otherwise identical test list. The native TxPert paper assay also
uses different normalization/control matching from this RICO CP10K/global-control
membership replay; none of these scores are native paper-table reproductions.

## Accounting for the rise in reported mean TEST PD

Original KL on original HOLD is0.570064. Released733 KL on the different released
TEST is0.580099; that change mixes test composition, training coverage, validation
selection and refitted inputs, so it is not a paired model improvement.
Adding970 training targets with released VAL/TEST fixed raises KL to0.589154:
+0.009055 on the same272 test targets. Lower MSE raises that to0.591721:
+0.002567 on the same test and frozen expanded inputs. These last two are paired
recipe comparisons, not a statement that all individual test cohorts benefit.

| Model / training protocol | Full own test mean | Shared79 mean | Own-test-only mean |
|---|---:|---:|---:|
| Original1427 KL |0.570064|0.571523|0.569470|
| Released733 KL |0.580099|0.564111|0.586644|
| Expanded1703 KL |0.589154|0.562070|0.600241|
| Expanded1703 lower MSE |0.591721|0.566165|0.602182|

Only the shared79 column uses the same targets across all four models. The
higher full-test average does not imply a uniform improvement on those targets.
Additional training improves predominantly the193 released-only targets in this
comparison; it slightly lowers shared79 under KL. No targets are deleted based
on these results. The decomposition does not isolate donor coverage from changes
to representation/control/shift fitting during training expansion.

The latest expanded validation winner is KL-only (VAL0.641489 after fixed readout
calibration; TEST0.589870). The lower-MSE comparison has TEST0.591721 but is not
the mean-validation winner. Both remain labeled research configurations.

## Final original1427/357/273 replay

Run36295144375 at040fed2 completed18 fits, six declared configurations and three
seeds each,180 updates. The original KL and lower-MSE controls reproduced their
old trained weights, selected policies and validation/HOLD predictions exactly.
No expanded-split model or supervised transform was imported. Original Family64,
response targets, control-state/shift predictions and donor values remain fixed.

| Original-split recipe | Mean TUNE PD | Canonical HOLD PD | Mean HOLD PD |
|---|---:|---:|---:|
| Historical KL reference, donor Family64 retained |0.341997786|0.570767845|0.570064394|
| Historical lower MSE replay, donor Family64 retained |0.343744910|0.568641896|0.570097345|
| Remove donor Family64, KL |0.338422128|0.562850224|0.564139197|
| Remove donor Family64, lower MSE |0.339128829|0.562754933|0.563918818|
| Response-only decoded-white keys, soft teacher, KL |0.338456680|0.566889859|0.568195871|
| Response-only decoded-white keys, soft teacher, lower MSE |0.339683073|0.568900262|0.569312856|

Lower MSE is0.1 initial canonical FIT parameter-gradient ratio throughout, not a
fixed transported numeric lambda. Historical lambda684.342282257 is reproduced;
response-only coefficient-white lambda237.280335430 and aligned decoded-white
lambda310.856640924 are recomputed on original FIT. Teacher temperature is
0.045657900070, or0.063921060098 for transferred multiplier1.4. Relative training
strength, model dimensions, optimizer, seed budget and validation grid are aligned.
The exact latest expanded readout beta=.75, transferred without retuning, lowers
original aligned KL to TUNE0.338140529/HOLD0.567916568 and aligned lower MSE to
TUNE0.339318191/HOLD0.569048321. It does not recover the original-split score.

## Interpretation and alignment recommendation

The same lower-MSE recipe does not yield0.59 on original HOLD: its exact replay
is0.570097. Removing donor Family64 alone costs0.006179 mean HOLD for lower MSE
and lowers mean TUNE too. The transferred decoded-white/soft-teacher recipe
recovers most HOLD performance, but its lower-MSE arm remains0.000784 below the
historical lower-MSE reference and0.004062 below its mean TUNE. Thus dropping
donor Family64 is not a free cross-split upgrade. These results are observational
comparisons for declared configurations; they do not establish a universal need
for donor identity or a mechanism for the split interaction.

Keep one implementation with explicit split manifests and source-typed donor
keys. Each split necessarily has its own fitted response/key transforms,
Family64 regression, control/shift predictors, donor bank, trained weights and
validation-selected policies. Do not reuse the1703-bank checkpoint on original
HOLD:172 original HOLD genes became expanded TRAIN and22 became released VAL.
Compared with original FIT, expanded TRAIN excludes200 old FIT genes and adds476
other genes; the net training count difference alone hides these replacements.

The expanded validation-selected preset remains response-only decoded-white KL;
the original replay does not support forcing that architecture change into the
original default. Retain the historical original reference and its lower-MSE
comparison, with response-only variants separately labeled. No production model
has been replaced. Also, choices transferred from the released validation search
have already been exposed to22 original-HOLD perturbations through validation.
These are developmental cross-protocol results, not pristine external confirmation.

## Verification and discovery

Actions36295144375 succeeded on mantra-rico-l4. Scoped Ruff/Pyright,31 focused
tests and4 existing graph-invariant tests passed. All36 selected TUNE/HOLD matrices
replayed exactly in a fresh process, and the two controls matched their historical
parameters, policies and predictions bit-for-bit. Viper Cloud snapshot
805f0cf4e530d7809b5ee89ab2c546c934306c0a56c5167fa6ab6bc8ba40aaeb
contains160 verified files, including source code, original input tensors, all
loss/gradient trajectories, fitted key transforms, checkpoints and predictions.
Compact downloaded receipts were hash-checked against this manifest.

Results and source provenance: provenance/response_objective/original_split_final/
with results/, composition.json and composition_audit.py. The descriptive audit
requires exact common gene axes and identical targets for shared IDs. It records
both exclusive test cohorts, all79 shared genes and source dataset hashes.
The audit does not change train/validation/test memberships or select candidates.

## Adopted decision — supersedes the recommendation above

The user adopts `aligned_mse` for the original split, prioritizing the shared
response-only donor architecture over the 0.000784 mean HOLD difference.
Keep the exact tested shift scale 1.0: mean TUNE 0.339683, canonical HOLD
0.568900, mean HOLD 0.569313. The expanded TxPert preset remains unchanged.
Exact configuration, checkpoint hashes and verified cloud references are in
`provenance/response_objective/original_split_final/accepted.json`.
