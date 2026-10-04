# Intact interaction112 and non-interaction prior ablations

The interaction embedding remains intact. It is divided by one FIT RMS scalar, not projected onto or residualized against any response-supervised embedding. A separate FIT-only grouped ridge builds non-interaction64. Their concatenation supplies the student, teacher biological conditioning and learned similarity head.

The final candidate adds independently reconstructed GO annotations to gene-family and CORUM in the non-interaction branch. No PPI/composite input enters that ridge. The full interaction union remains BioGRID, IntAct, HuRI, APID, Complex Portal and ComPPI evidence with provider and compartment features. Biological overlap (e.g. CORUM/Complex Portal) is not claimed to disappear.

GO improves TUNE and HOLD in all three paired seeds at epoch16. Canonical HOLD is **0.590928870**; three-seed mean is **0.589992022**, which remains0.000007978 below0.590000. Mean gain over the matched clean base is **+0.001251978**. ESM is flat, Pfam is negative, CORUM removal slightly hurts, and Reactome shows a small canonical gain. No further combinations were run.

## Design

First screen: canonical seed123460, six arms, epochs8/16/20. Follow-up: repeat base and GO at all three student seeds, plus separate canonical Pfam-domain and Reactome additions. No combinations of the added priors are selected from this screen. GO and ESM use independent modern FIT-only PCA256 and an availability indicator; Pfam and Reactome use row-normalized binary memberships. New source ridge penalties are1, ridge scale100000, output64. All priors are pinned materialized modern sources, not newly downloaded in this experiment.

The student is freshly initialized. Scalar normalization is accompanied by inverse first-layer weight scaling to preserve its random raw-input function; it still changes effective optimization. The teacher retains its first64 random query columns and starts extra112 columns at zero, then trains all columns. The learned similarity head starts at[I64,0] and uses the same0.1/64 Frobenius anchor as prior probes. Training and inference both use T0.2/family4, all1427 donors. Teacher checkpoint25; student curves8/16/20. No slower residual-column optimizer rule is used.

Response basis, donor values, decoder, cluster predictor, ctrl19, gene shift and privileged teacher FIT-response contract remain fixed. The teacher biological conditioning and student are rebuilt for each identity. No previous predictor's outputs are fitting targets. No additional Step03: Step02 and Step03 HOLD coincide.

All parameters fit on FIT only; no FIT+TUNE refit. HOLD-guided development selection is explicitly authorized, so HOLD is not an independent test. TUNE is reported. Teacher-to-TUNE observed-response alignment is unavailable in this harness and is stored as null, not fabricated.

## Matched epoch16 canonical screen

| Arm | TUNE | HOLD | Difference vs balanced split |
|---|---:|---:|---:|
| split_raw_learned | 0.364332473 | 0.585306805 | -0.004176981 |
| split_balanced_learned | 0.365308216 | 0.589483786 | +0.000000000 |
| split_scale4_learned | 0.364418208 | 0.585803205 | -0.003680581 |
| split_go_learned | 0.367272210 | 0.590928870 | +0.001445084 |
| split_esm_learned | 0.365646515 | 0.589379121 | -0.000104665 |
| split_no_corum_learned | 0.365182005 | 0.589178273 | -0.000305514 |
| split_domain_learned | 0.363876042 | 0.586302032 | -0.003181755 |
| split_reactome_learned | 0.367678644 | 0.589643446 | +0.000159660 |

## Paired seed confirmation at epoch16

| Seed | Base TUNE | Base HOLD | GO TUNE | GO HOLD | GO minus base HOLD |
|---|---:|---:|---:|---:|---:|
| 123460 | 0.365308216 | 0.589483786 | 0.367272210 | 0.590928870 | +0.001445084 |
| 123461 | 0.365523872 | 0.589433134 | 0.366929288 | 0.590948588 | +0.001515454 |
| 123462 | 0.362096219 | 0.587303213 | 0.364134937 | 0.588098608 | +0.000795396 |
| Mean | 0.364309436 | 0.588740044 | 0.366112145 | 0.589992022 | +0.001251978 |

Previous residualized frozen candidate: canonical HOLD0.589434833, mean HOLD0.588506627. GO candidate mean change: +0.001485396. This cross-recipe comparison includes changes to identity and training/inference settings; use paired base-versus-GO for the isolated source effect.

At epoch16 GO also improves query-only HOLD in all three seeds. HOLD entropy-effective donor counts change from277–279 for the base to252–256 with GO, with top-donor mass changing from9.1–9.4% to9.3–9.5%. All1427 FIT donors remain available; the change is weight concentration, not donor removal.

## Verification and provenance

Canonical base/GO repeats reproduced every saved prediction hash and active identity/key hash exactly. Every completed arm passed fresh-process identity, teacher-key and prediction replay with max error0.0. Each cloud snapshot was fully verified.

- Actions [36387078096](https://github.com/pvd232/rico-rebuild/actions/runs/36387078096); source `2c8d6990c2d70f6b3535b8c2af2eb1e076c1fa1f`; Viper `b5254af156dea6cef612cbbdcb02c1622621e6de624d49761a92a8fb95dbe55a`; 191 files, 983418676 bytes.
- Actions [36387342869](https://github.com/pvd232/rico-rebuild/actions/runs/36387342869); source `cd6dc4db428bdd43220059775a0e0691112524ff`; Viper `74918d786f42d8ebd4449af444209924d1e51614684fc1e7e34eb531685cb21f`; 213 files, 1156521594 bytes.

The raw receipts retain per-epoch loss terms, FIT/TUNE coefficient correlation, query-only HOLD, identity stable ranks/cosines, teacher alignment, entropy/effective donors, top-donor concentration and family/response logit statistics. Inherited `teacher`/`teacher_keys` input hashes identify archived preparation dependencies; `active_teacher`/`active_keys` identify the actual rebuilt teacher used for predictions. In the first run only, the inherited diagnostic field `learned_residual_head_weight_norm` means the interaction-column weight norm; there is no residualization.

## Every completed evaluation

| Run | Arm | TUNE | Step02 HOLD | Step03 HOLD | Query-only HOLD |
|---|---|---:|---:|---:|---:|
| 36387078096 | split_raw_learned_e8_s123460 | 0.364861735 | 0.587039796 | 0.587039796 | 0.540108509 |
| 36387078096 | split_raw_learned_e16_s123460 | 0.364332473 | 0.585306805 | 0.585306805 | 0.541386385 |
| 36387078096 | split_raw_learned_e20_s123460 | 0.363986444 | 0.586674091 | 0.586674091 | 0.540984552 |
| 36387078096 | split_balanced_learned_e8_s123460 | 0.365610387 | 0.588987268 | 0.588987268 | 0.540534174 |
| 36387078096 | split_balanced_learned_e16_s123460 | 0.365308216 | 0.589483786 | 0.589483786 | 0.544522777 |
| 36387078096 | split_balanced_learned_e20_s123460 | 0.365354919 | 0.588842979 | 0.588842979 | 0.544101744 |
| 36387078096 | split_scale4_learned_e8_s123460 | 0.364924735 | 0.587333489 | 0.587333489 | 0.540026181 |
| 36387078096 | split_scale4_learned_e16_s123460 | 0.364418208 | 0.585803205 | 0.585803205 | 0.541656030 |
| 36387078096 | split_scale4_learned_e20_s123460 | 0.364278106 | 0.586674628 | 0.586674628 | 0.541262004 |
| 36387078096 | split_go_learned_e8_s123460 | 0.367046186 | 0.589257136 | 0.589257136 | 0.541733747 |
| 36387078096 | split_go_learned_e16_s123460 | 0.367272210 | 0.590928870 | 0.590928870 | 0.546313998 |
| 36387078096 | split_go_learned_e20_s123460 | 0.367107152 | 0.590191963 | 0.590191963 | 0.545863243 |
| 36387078096 | split_esm_learned_e8_s123460 | 0.365968027 | 0.588895084 | 0.588895084 | 0.540490301 |
| 36387078096 | split_esm_learned_e16_s123460 | 0.365646515 | 0.589379121 | 0.589379121 | 0.544295086 |
| 36387078096 | split_esm_learned_e20_s123460 | 0.365855371 | 0.588359679 | 0.588359679 | 0.543626694 |
| 36387078096 | split_no_corum_learned_e8_s123460 | 0.365461916 | 0.588630716 | 0.588630716 | 0.540338872 |
| 36387078096 | split_no_corum_learned_e16_s123460 | 0.365182005 | 0.589178273 | 0.589178273 | 0.544112345 |
| 36387078096 | split_no_corum_learned_e20_s123460 | 0.365161767 | 0.588556535 | 0.588556535 | 0.543649617 |
| 36387342869 | split_balanced_learned_e8_s123460 | 0.365610387 | 0.588987268 | 0.588987268 | 0.540534174 |
| 36387342869 | split_balanced_learned_e16_s123460 | 0.365308216 | 0.589483786 | 0.589483786 | 0.544522777 |
| 36387342869 | split_balanced_learned_e20_s123460 | 0.365354919 | 0.588842979 | 0.588842979 | 0.544101744 |
| 36387342869 | split_go_learned_e8_s123460 | 0.367046186 | 0.589257136 | 0.589257136 | 0.541733747 |
| 36387342869 | split_go_learned_e16_s123460 | 0.367272210 | 0.590928870 | 0.590928870 | 0.546313998 |
| 36387342869 | split_go_learned_e20_s123460 | 0.367107152 | 0.590191963 | 0.590191963 | 0.545863243 |
| 36387342869 | split_domain_learned_e8_s123460 | 0.364424107 | 0.587329540 | 0.587329540 | 0.539551881 |
| 36387342869 | split_domain_learned_e16_s123460 | 0.363876042 | 0.586302032 | 0.586302032 | 0.541069618 |
| 36387342869 | split_domain_learned_e20_s123460 | 0.363899802 | 0.585195645 | 0.585195645 | 0.540647905 |
| 36387342869 | split_reactome_learned_e8_s123460 | 0.367291808 | 0.587049861 | 0.587049861 | 0.540736879 |
| 36387342869 | split_reactome_learned_e16_s123460 | 0.367678644 | 0.589643446 | 0.589643446 | 0.545373654 |
| 36387342869 | split_reactome_learned_e20_s123460 | 0.367676734 | 0.589450700 | 0.589450700 | 0.545277998 |
| 36387342869 | split_balanced_learned_e8_s123461 | 0.365685164 | 0.588755506 | 0.588755506 | 0.542981999 |
| 36387342869 | split_balanced_learned_e16_s123461 | 0.365523872 | 0.589433134 | 0.589433134 | 0.545549527 |
| 36387342869 | split_balanced_learned_e20_s123461 | 0.364862898 | 0.587727972 | 0.587727972 | 0.543618040 |
| 36387342869 | split_go_learned_e8_s123461 | 0.366830780 | 0.589636755 | 0.589636755 | 0.544211563 |
| 36387342869 | split_go_learned_e16_s123461 | 0.366929288 | 0.590948588 | 0.590948588 | 0.547268932 |
| 36387342869 | split_go_learned_e20_s123461 | 0.366194278 | 0.589277652 | 0.589277652 | 0.545102601 |
| 36387342869 | split_balanced_learned_e8_s123462 | 0.364188540 | 0.587848540 | 0.587848540 | 0.541864160 |
| 36387342869 | split_balanced_learned_e16_s123462 | 0.362096219 | 0.587303213 | 0.587303213 | 0.542953104 |
| 36387342869 | split_balanced_learned_e20_s123462 | 0.361262487 | 0.587181811 | 0.587181811 | 0.542999404 |
| 36387342869 | split_go_learned_e8_s123462 | 0.365649422 | 0.588467925 | 0.588467925 | 0.543200987 |
| 36387342869 | split_go_learned_e16_s123462 | 0.364134937 | 0.588098608 | 0.588098608 | 0.544697567 |
| 36387342869 | split_go_learned_e20_s123462 | 0.363216013 | 0.587807725 | 0.587807725 | 0.543965066 |
