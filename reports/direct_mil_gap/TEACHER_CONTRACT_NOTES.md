# Historical teacher input contract: next bounded probe

Read-only source tracing during the cross-fitting run confirms that the earlier architecture/objective port did not reconstruct the old teacher inputs. These are contract findings, not measured gains.

Sources in the historical `mantra` checkout:

- `experiments/v1938_sota_clean_repro/src/step02/mil_proto/loader.py::build_bags`: selected `matched_response_coeff_control_program` concatenates 210 cell-level matched-response coefficients and the cell's control-program coordinates; 192 evenly selected cells per perturbation.
- `.../mil_proto/transforms.py::standardize_fit_tune`: normalize flattened sampled FIT bags, including zero-padded positions, then apply the FIT statistics. The modern teacher instead scales 64-D cell projections using perturbation-level response means/stds. Padding is masked during attention but changes the historical normalization statistics.
- `.../mil_proto/transforms.py::select_teacher_query_rows`: `core_response` uses core83 plus response40. Historical selected metadata reports 123 conditioning columns, additive conditioning, teacher epoch48. This is separate from the known 176-D single student's descriptor.
- `.../step00/core83/transforms.py`: old core83 is ctrl19 plus a64-D control-coefficient SVD tail, with historical FIT+TUNE preprocessing. Reusing it would violate the strict current reconstruction contract. The current control representation has20 columns; it must remain frozen, not be truncated just to reproduce an old width.
- `.../step00/response_block/transforms.py`: response40 comprises signed raw hard16, rotated soft-semantic16, and rotated spectral8 occupancy, with direct FIT rows and FIT-donor retrieval for deployment rows. A generic40-D PCA would not be an exact reconstruction.

Cheap next normalization probe: same current64-D cell information, same teacher architecture/objective/epoch10, same student descriptor/epoch16; change only normalization to sampled-FIT valid-cell moments and separately to the historical padding-inclusive moments. Do not invert a64-D projection to invent a210-D bag. Hold controls, response basis, donor values, scorer and readout fixed. First require exact replay of the full-FIT epoch10 teacher through the training helper. This probe does not claim to reconstruct the full historical teacher.

If normalization fails its predeclared TUNE gate, stop that branch and move to cell-feature content or conditioning. Reconstruct raw-cell210 coefficients from raw projected treated/control inputs when needed; retain the existing control predictor and shift. Rebuild any response/route mappings on FIT only. Never call a surrogate projection or archived FIT+TUNE-dependent descriptor the exact historical contract.
