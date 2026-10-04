# Cis source paths and learned amplification

The largest measured source of final-layer cis harm is the region-evidence self path. Two learned maps strongly amplify a small set of directions after multimodal fusion: the first-layer region self projection and the final region-to-gene value projection. Removing their amplification improves HOLD in all three saved checkpoints. A scalar reduction matched on FIT recovers most of the same gain. These frozen-checkpoint controls support excessive evidence-message strength as a concrete contributor to the generalization failure.

The original fused representation has effective rank 20.18 in the alignment-on checkpoint. After the region self map it is 5.75; after the cis value map it is 1.98. The maximum singular gain of their product rises from 1 at initialization to 8.83. In the fixed-unit-gate run, the product gain reaches 11.70 and effective rank falls from 17.25 to 1.38. Thus fixing gate amplitude leaves a substantial learned amplification route available. Both maps strengthen more in the unit-gate run, consistent with compensation for the reduced gates.

Effective rank here is the exponential entropy of centered variance across singular directions. All 64 algebraic dimensions remain: the product's minimum singular values are positive. These measurements identify concentration and amplification, and do not demonstrate irreversible information loss.

## Source localization

Each final cis message was decomposed additively into four paths, retaining the original attention, evidence gates, relation weights, self/message blend, and all preceding computation:

1. Region assay evidence through the region self projection.
2. TF/gene response information through occupancy-to-region messages.
3. The query gene's imputed response sent gene-to-region-to-the-same-gene.
4. Other genes' responses sent gene-to-region-to-query-gene.

The query response is withheld by the existing donor-exclusion policy; the third path carries its imputation, not its measured response. Removing the evidence path accounts for 82.1% of the gain from removing the complete final cis message in the learned-gate checkpoint, 88.7% in the unit-gate checkpoint, and 68.9% with alignment off. These are ratios of local intervention effects, not an additive causal variance partition. The reverse-cis return loop is a substantially smaller contributor in this screen.

## Translation controls

Let E be encoded region evidence, S the region self map, and V the final cis value map. Holding blends, attention and gates fixed, the evidence path is linear through V S. The probe aggregates E and S E separately for each attention head, then reconstructs the original message through the corresponding projection rows. This also permits replacing the composed map without altering the TF or reverse-cis paths.

For each map's SVD U diag(s) Vh, the polar control uses U Vh: learned orientation is preserved and singular gains become one. The combined-map control applies this to the product of the two maps. Its scalar comparator scales the original evidence message to the polar control's RMS, measured on 256 predetermined FIT queries. The FIT sample also supplies centering vectors and the first principal direction. No TUNE or HOLD outcome is used to fit these controls.

The scalar control explains 93.5% of the combined polar control's HOLD recovery with learned gates, 96.5% with unit gates, and 86.2% with alignment off. Consequently, much of the recovery can be obtained by reducing message amplitude; the results provide weaker evidence for needing a particular new orientation. Removing only the first FIT principal direction improves mean HOLD in all three checkpoints, but its paired bootstrap interval crosses zero in the two alignment-on runs. The dominant direction is not established as the sole harmful component.

The bounded scalar gates and the nominal 5% regulatory mixing share do not bound vector magnitudes. The two learned projections can amplify the evidence before that mixture. Their strongest gains compound almost maximally: the composed maximum singular gain is 99.2% of the product of the separate maxima with learned gates and 99.3% with unit gates.

## What this resolves

The assay representations retain appreciable variation before these two maps. On 4,818 unique FIT-linked regions, the learned-gate checkpoint has effective ranks 9.16 for ATAC, 10.58 for histone, 15.85 for binding, and 20.18 after fusion. The measurable concentration occurs mainly downstream of fusion. The 9,792-to-32 binding projection's preservation of task-useful information remains untested by these rank statistics.

The mechanism occurs with teacher alignment both enabled and disabled. Alignment is therefore not required for it. Removing alignment also leaves substantial other damage: the corrected alignment-off checkpoint remains below the previous heterogeneous baseline. Likewise, none of these inference controls establishes a trained model that beats that baseline.

The next matched training correction should constrain the gain of the region self and cis value maps, keep the prior successful backbone/readout and original alignment setting controlled, and monitor their composed singular gain and actual contribution RMS. Fixed gate values alone did not constrain these quantities. A gain-constrained training run is needed before claiming a durable fix. This investigation does not justify changing only the binding width.

## Verification and limits

Both probes ran on L4 using frozen epoch-16 checkpoints, seed 123460, pinned assets, unchanged calibrated readout (temperature multiplier 0.975, response gain 2, shift ridge 100), and query-excluded FIT donors. Source decomposition took 29.86 seconds and translation diagnostics took 28.89 seconds, including setup. Tensor decomposition, projection composition, and baseline prediction replay were checked by assertions. Cached baseline readout is bitwise exact; additive decompositions differ by at most 1.53e-5 in internal activations, within the specified floating-point tolerances. Model state hashes remain unchanged. No training was launched.

The evidence is from one training seed and exploratory reuse of TUNE/HOLD. Intervention effects do not identify all causes of the baseline gap. The paired perturbation bootstrap below is descriptive, does not account for correlated genes or adaptive investigation, and supplies no independent confirmation.

The JSON files contain every TUNE/HOLD result and per-perturbation changes, checkpoint and script hashes, initial/trained representation statistics, full singular spectra, FIT indices and verification receipts. Reproduce with `tools/probe_cis_source_paths.py --out <fresh-directory>` and `tools/probe_cis_translation_geometry.py --out <fresh-directory>` on the recorded runtime and checkpoint roots. Both scripts use GPU tensors for decompositions and inference; host transfers are confined to reporting and setup metadata.

## Recorded measurements

The following tables are generated directly from `cis_source_paths.json` and `cis_translation_geometry.json`.

### Representation and map statistics

| Checkpoint | Fused rank | After self rank | After cis value rank | Composed maximum gain |
| --- | ---: | ---: | ---: | ---: |
| learned | 20.179 | 5.753 | 1.979 | 8.833 |
| unit | 17.254 | 3.277 | 1.380 | 11.699 |
| alignment_off | 18.213 | 6.204 | 2.198 | 7.400 |

### Source controls

| Intervention | Learned TUNE | Learned HOLD | Unit TUNE | Unit HOLD | Alignment-off TUNE | Alignment-off HOLD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Heterogeneous baseline | 0.662507760 | 0.618852720 | 0.662507760 | 0.618852720 | 0.662507760 | 0.618852720 |
| real | 0.662339774 | 0.618187952 | 0.662475736 | 0.618266270 | 0.665356376 | 0.614423290 |
| evidence_fit_mean_only | 0.661818982 | 0.618547566 | 0.661945528 | 0.618504594 | 0.664929339 | 0.615595397 |
| only_other_gene_return | 0.662005334 | 0.618765692 | 0.662092384 | 0.618688620 | 0.665009249 | 0.615769716 |
| only_region_evidence | 0.662430182 | 0.618290677 | 0.662518058 | 0.618321011 | 0.665423448 | 0.614850883 |
| only_root_gene_return | 0.661907652 | 0.618721638 | 0.662067158 | 0.618679083 | 0.664990787 | 0.615665863 |
| only_tf_response | 0.662020610 | 0.618696138 | 0.662077981 | 0.618646785 | 0.664902046 | 0.615439427 |
| remove_all_fit_means | 0.662464239 | 0.618310805 | 0.662621349 | 0.618424781 | 0.665282928 | 0.614127949 |
| remove_evidence_fit_mean | 0.662450541 | 0.618303036 | 0.662602911 | 0.618407999 | 0.665307068 | 0.614161482 |
| remove_other_gene_return | 0.662342990 | 0.618185323 | 0.662476271 | 0.618265208 | 0.665353053 | 0.614419707 |
| remove_region_evidence | 0.661919811 | 0.618659350 | 0.662052318 | 0.618639805 | 0.664891934 | 0.615347529 |
| remove_root_gene_return | 0.662432072 | 0.618216019 | 0.662499300 | 0.618271997 | 0.665361263 | 0.614494617 |
| remove_tf_response | 0.662334131 | 0.618264456 | 0.662493869 | 0.618316267 | 0.665419657 | 0.614782624 |
| zero_cis | 0.662007192 | 0.618762402 | 0.662092656 | 0.618687376 | 0.665005630 | 0.615764002 |

### Translation controls

| Intervention | Learned TUNE | Learned HOLD | Unit TUNE | Unit HOLD | Alignment-off TUNE | Alignment-off HOLD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Heterogeneous baseline | 0.662507760 | 0.618852720 | 0.662507760 | 0.618852720 | 0.662507760 | 0.618852720 |
| real | 0.662339774 | 0.618187952 | 0.662475736 | 0.618266270 | 0.665356376 | 0.614423290 |
| polar_cis_value | 0.662083894 | 0.618499542 | 0.662196111 | 0.618533407 | 0.665065126 | 0.615066594 |
| polar_combined_maps | 0.661979087 | 0.618597397 | 0.662095232 | 0.618606907 | 0.664936458 | 0.615249098 |
| remove_evidence | 0.661919811 | 0.618659350 | 0.662052318 | 0.618639805 | 0.664891934 | 0.615347529 |
| remove_fit_pc1 | 0.661862789 | 0.618387452 | 0.661946835 | 0.618438920 | 0.664902663 | 0.615577641 |
| retain_fit_pc1_and_mean | 0.662297309 | 0.618348709 | 0.662473628 | 0.618333678 | 0.665394500 | 0.614420219 |
| scalar_match_cis_value | 0.662104359 | 0.618494175 | 0.662210654 | 0.618535361 | 0.665150640 | 0.614985196 |
| scalar_match_combined | 0.662025570 | 0.618570913 | 0.662125522 | 0.618595086 | 0.665058772 | 0.615135077 |

### Paired HOLD uncertainty

10,000 perturbation bootstrap draws; seed 20260930; percentile intervals. Positive changes favor the intervention.

| Checkpoint | Intervention | Mean delta | 95% interval |
| --- | --- | ---: | --- |
| learned | remove_region_evidence | +0.000471398 | [+0.000083881, +0.000893004] |
| learned | polar_combined_maps | +0.000409446 | [+0.000073680, +0.000776570] |
| learned | scalar_match_combined | +0.000382961 | [+0.000082365, +0.000709875] |
| learned | remove_fit_pc1 | +0.000199500 | [-0.000154384, +0.000565273] |
| unit | remove_region_evidence | +0.000373535 | [+0.000033304, +0.000730216] |
| unit | polar_combined_maps | +0.000340637 | [+0.000029572, +0.000665821] |
| unit | scalar_match_combined | +0.000328816 | [+0.000040027, +0.000631702] |
| unit | remove_fit_pc1 | +0.000172650 | [-0.000151420, +0.000499829] |
| alignment_off | remove_region_evidence | +0.000924239 | [+0.000161507, +0.001698608] |
| alignment_off | polar_combined_maps | +0.000825808 | [+0.000166322, +0.001495323] |
| alignment_off | scalar_match_combined | +0.000711787 | [+0.000147590, +0.001284829] |
| alignment_off | remove_fit_pc1 | +0.001154351 | [+0.000334804, +0.002014848] |
