# Regulatory component localization

Completed in 32.47 seconds on L4. Both final epoch16 checkpoints, seed123460; no training. Original predictions and restoration replay exactly. One shared region permutation, seed20260930. Earlier heterogeneous baseline: TUNE 0.662508, HOLD 0.618853.

| Intervention | Alignment on TUNE | Alignment on HOLD | Alignment off TUNE | Alignment off HOLD |
| --- | ---: | ---: | ---: | ---: |
| Unchanged checkpoint | 0.662340 | 0.618188 | 0.665356 | 0.614423 |
| Occupancy relations off | 0.662323 | 0.618177 | 0.665348 | 0.614695 |
| Cis relations off | 0.662037 | 0.618890 | 0.664946 | 0.616266 |
| All regulatory relations off | 0.661989 | 0.618872 | 0.664934 | 0.616230 |
| All evidence gates = 1 | 0.662163 | 0.618584 | 0.665295 | 0.615533 |
| Constant mean gates | 0.662333 | 0.618194 | 0.665366 | 0.614575 |
| Shuffle ATAC | 0.662111 | 0.618179 | 0.664688 | 0.614618 |
| Shuffle histone | 0.661779 | 0.618410 | 0.665181 | 0.615572 |
| Shuffle binding | 0.661073 | 0.618106 | 0.664876 | 0.615591 |
| Shuffle measured-region features | 0.662440 | 0.618100 | 0.665343 | 0.614586 |

## Findings

The cis relation pair accounts for most of the harmful regulatory contribution. Removing region-to-gene and gene-to-region relations improves HOLD by 0.000702 with alignment and 0.001843 without it. Removing the occupancy pair changes HOLD by -0.000011 and +0.000271. The combined removal is slightly less beneficial than cis removal alone; interactions prevent adding individual effects.

Constant mean gates retain nearly all of the original performance: HOLD changes +0.000006 on and +0.000152 off. Neutral gates at 1 improve HOLD by +0.000396 and +0.001110. This supports excessive amplitude as a contributing mechanism. The all-gates intervention changes both relation families, so it does not alone identify the causal gate family.

Global unweighted unique-pair means are occupancy 1.885768 / cis 1.974830 with alignment, and occupancy 1.315415 / cis 1.933361 without alignment. The cis gates are near the upper bound in both models. Replacing each family with its mean removes edge-specific variation while preserving the mean across the global unique-pair table; it does not preserve every query’s edge-weighted mean.

Histone shuffling improves HOLD in both models (+0.000223 / +0.001149). Binding shuffling changes HOLD by -0.000082 / +0.001168. ATAC and measured-region perturbations are smaller. These results give no special priority to widening the binding encoder. Shuffles break cross-modal correspondence, so their effects cannot be interpreted as isolated estimates of intrinsic modality value.

## Where the cis route hurts

With alignment on, the lowest FIT-similarity quartile improves by +0.003348 when cis relations are removed, versus +0.000354 in the highest quartile. With alignment off, the changes are +0.002567 and +0.000411. Thresholds come from FIT, so HOLD group sizes differ (28, 56, 83, 105). Lower similarity is associated with greater damage in this screen; subgroup differences are descriptive.

For alignment on, degree-quartile changes are -0.000183, +0.001369, +0.001132, +0.000356 (n=46,76,54,96). For alignment off, they are +0.002274, +0.002565, +0.002493, +0.000700. Damage is not monotonically increasing with degree.

The available quick TF flag is a limited HGNC-family-label proxy: only four HOLD genes have a family containing the literal phrase “transcription factor.” Absence of this label means unclassified, not non-TF. These groups do not support a TF/non-TF conclusion. Separately, five HOLD genes are represented as regulators in the AG occupancy graph; cis removal changes their mean by -0.000399 on and +0.008811 off. Those counts are too small for a stable subgroup conclusion.

| Checkpoint | Largest improvements after cis removal |
| --- | --- |
| on | PPP4R2 +0.0450, SAP18 +0.0232, SCAF1 +0.0169, E4F1 +0.0150, AP2S1 +0.0147 |
| off | SPCS3 +0.0923, GFER +0.0514, ZNF335 +0.0417, E4F1 +0.0407, ELP5 +0.0402 |

## Mapping and evidence audit

All 5738 regions have AG evidence. Gene/region edge arrays match their archived tables; HGNC IDs and region coordinates are unique; region indices are contiguous; split gene names match prediction rows. Reconstructing regulator-specific occupancy evidence from the region profiles and archived channel-to-regulator mapping reproduces the saved inputs within 2e-6 absolute tolerance and 1e-5 relative tolerance. Asset hashes pass the existing setup checks.

The largest cis-removal improvements occur at genes with covered AG regions and published ABC links: PPP4R2, SAP18, SCAF1, E4F1 and AP2S1 for alignment on; SPCS3, GFER, ZNF335, E4F1 and ELP5 for alignment off. This audit found no missing-profile or indexing explanation for those cases. Biological validity of the published links remains a separate question.

## Selected next matched training experiment

Compare learned cis gates against cis gates fixed at 1 from initialization. Keep occupancy gates learned, preserve all regulatory edges and encoders, retain alignment weight1, the original seed/input stream, 16-epoch schedule and fixed final checkpoint, and use GPU-resident execution. Reuse the established matched reference after initialization/RNG parity checks. This tests whether limiting cis amplification during learning improves generalization, beyond the inference-time reduction already observed. TUNE supplies the comparison criterion; report HOLD for both as exploratory follow-up. No training has been launched by this checkpoint screen.

## Scope

Both directions of each relation family are disabled together. Modalities use the same region permutation and paired element/context views. Binding shuffling also reconstructs regulator-specific occupancy inputs from the shuffled region evidence, retaining regulator identity and assay-category masks. Measured-region shuffling moves only its four features; cis-link features, topology, lengths and AG availability remain fixed. Single seed and single shuffle; fixed-checkpoint interventions do not establish the retrained result. Full paired per-perturbation scores, TUNE/HOLD group breakdowns and hashes are in localization.json.
