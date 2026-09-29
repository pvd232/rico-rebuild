# Fully response-aligned Direct-MIL Intact-Interaction + GO

All response-dependent MIL stages now use the restored FIT response contract: 202,537 FIT treated cells; the rebuilt direct-SVD210 response basis and exact gene-centered ridge coefficient encoder; rebuilt FIT-only teacher64 projection and normalization; rebuilt210 teacher supervision, student targets and donor values. The shared GO/gene-family/CORUM64 plus intact interaction112 prior already used these rebuilt response targets and remains identical across teacher, student and learned similarity head.

The teacher bags were rebuilt from raw FIT expression, not inverted from cached64-D embeddings. Frozen control-program states (including the previously fitted states for the5,386 restored cells) determine the unchanged OT matching rule, recomputed over the restored cells and anchored to the approved matched-control means. The cluster control predictor, current10,576 control population, ctrl19/control20 and alpha10,000 gene-shift model remain fixed. This is the explicitly approved control boundary, not an unnoticed legacy response dependency.

Teacher input remains64-D and supervision210-D. Different architectural widths and the FIT-only target z-score/inverse transform are intentional; they share one underlying response coefficient frame. Up to192 FIT cells per perturbation are deterministically sampled from the restored population. Teacher25/student16, initialization recipe, losses and T0.2/family4 scorer remain fixed.

## Three-seed results

| Seed | Previous TUNE | Aligned TUNE | Previous HOLD PD | Aligned HOLD PD | HOLD change |
|---|---:|---:|---:|---:|---:|
| 123460 | 0.367272210 | 0.366205491 | 0.590928870 | 0.589566550 | -0.001362320 |
| 123461 | 0.366929288 | 0.367054806 | 0.590948588 | 0.590382417 | -0.000566172 |
| 123462 | 0.364134937 | 0.363218174 | 0.588098608 | 0.586170232 | -0.001928376 |

Mean HOLD: **0.589992022 → 0.588706400**, change **-0.001285623**. Mean TUNE change **-0.000619321**. Step02 and Step03 scores coincide; no additional calibration.

All three previous frozen models replayed exactly before training. Fresh-process verification reproduces every new teacher key and FIT/TUNE/HOLD prediction with max absolute error0.0. No FIT+TUNE refit; all parameters fitted on FIT only. HOLD is an explicitly authorized development metric, not an independent test estimate.

The prior partial-frame experiment, run36525448477, had mean HOLD0.589121629. This run additionally restores the teacher cell population and replaces its old uncentered encoding formula with the exact donor encoder. These two additional changes are bundled; this run does not separately attribute their effects.

Full-population projected mean consistency error: 5.24520874e-06; verified source pool202,537, sampled valid cells172232.

Actions: https://github.com/pvd232/rico-rebuild/actions/runs/36526124468; executed source `260bf432b55b5f28b93a48559762291756cea96e`; Viper `4009e5d9ca7be768f1f969a7e3ef743946127035aff0d4c5dbf01d4ddf696829`; 83 verified files / 886856748 bytes.
