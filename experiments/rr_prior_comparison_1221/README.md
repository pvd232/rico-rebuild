# Incremental MIL input reconstruction

[VIPER assembly 01MACZBK01G64ZC0NK4RFPHM3T](../model_mil_source_rebuild/runs/canonical/01MACZBK01G64ZC0NK4RFPHM3T/resolved.yaml) used [seven rebuilt inputs and nine unchanged training inputs](source_inputs.json) plus the existing HOLD split and targets. The [original assembly](../rr_qc_e05_mil_inputs/runs/canonical/01MACT8Q6Q2W0VYS16RPZF4KFP/resolved.yaml) supplied the comparison. The catalog, split, matched populations, response geometry, cell pool, dictionary, Family64, control components and residual atlas kept their producer references. No control fitting, matching or annotation build was repeated.

| Rebuilt input | Result against the earlier assembly |
|---|---|
| Signed regulatory edges | All 30,927 edges identical |
| Unsigned regulatory edges | All 86,501 edges identical |
| ENCODE and AlphaGenome features | Identical |
| DepMap relation | Identical |
| GenePT64 | Identical |
| Process exposures | All 42,786 assignments agree after mapping node indices to process IDs. One additional unsupported reaction changes the pooled denominator. |
| Interaction features | The earlier archive used the provider union, compressed from 12,360 columns. The current MIL plan uses STRING v12.0, compressed from 2,057 columns. Both produce 112 coordinates. |

[Output hashes and array comparisons](comparison.json) cover each rebuild. The [publisher records](../mil_prior_sources_1221/source_inputs.json) cover the successful direct downloads. The original GenePT archive was retrieved from Zenodo, checked against the pinned SHA-256 digest, and supplied via the project source store after the direct VIPER request failed. The four pinned AlphaGenome files are source predictions reused to recompute RICO regulatory features. The [Ensembl lookup](../reactome_transcripts) ran against Reactome 97. The [MitoCarta stream repair](../../src/rico/priors/process_exposures.py) allowed VIPER to verify the still-open input on the second process build.

The added state is REACTOME:BiochemicalReaction2813. The 3,789 FIT-supported states still yield 2,980 supported groups. The fallback pool grew from 10,495 to 10,496 states and the total representation remains 2,981. With the [earlier seed 123464](../ridge_family64_rr_e05_s123464/RESULT.md) process weights fixed, the maximum absolute change in normalized activity over HOLD was 3.77 × 10⁻⁷. The graph comparison therefore combines the interaction source change with a small pooling change.

The new assembly changed only response_data.pt and its manifest. The saved dependency tensors, cell pool and TUNE targets match the preceding assembly byte for byte. The rebuilt control baseline differs from the historical paper targets. See the [target comparison](../ridge_family64_rr_e05_s123464/RESULT.md) before comparing scores.
