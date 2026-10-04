# Frozen asymmetric Hopfield split presets

The selected release is the September 27 `training_warmer` configuration,
with canonical seed 123457 and replications 123458 and 123459.

| Preset | FIT / TUNE / HOLD | Canonical HOLD Pearson Δ | Three-seed mean |
|---|---|---:|---:|
| Expanded | 1,703 / 82 / 272 | 0.5959141545978965 | 0.5952368711491661 |
| Original | 1,427 / 357 / 273 | 0.5697837420832559 | 0.5699130200510790 |

[Active pointer](../models/archive/asymmetric_hopfield_20260927.json) ·
[Frozen configuration](../configs/frozen_asymmetric_hopfield_split_presets_2026-09-27.json) ·
[Replay verification](archive/provenance/response_objective/paired_finishing_pass/warmer_softmax/verification.json) ·
[Viper Cloud publication](archive/provenance/response_objective/paired_finishing_pass/warmer_softmax/freeze_cloud.ref.json).

Each preset has its own FIT-derived inputs, weights, and validation-selected
checkpoint and retrieval settings. The configuration records all checkpoint,
prediction, data, and key-transform hashes and their model snapshot.

The pinned receipt and reproduction code revision is
`13bd59cdade0978dff9105ce6a91c83d14e69e45`.
Training source: `168dc686e8e2109724dd968103b5193e97b5e1d4`.
Replay source: `94395ee360c3084d6e8d441ad35b70d6222602a3`.
Reproduction uses the pinned source and the corresponding preset's artifacts.

Verification records six checkpoint hash checks and exact replay of twelve
prediction matrices. This release uses Viper Cloud publication and checkpoint
replay; native Viper stage execution is recorded as false. The GitHub artifact
mirror exceeded its storage quota; training, replay, and Viper publication
succeeded.

The user adopted the configuration after inspecting validation and HOLD results.
Within each fit, validation selected the checkpoint. HOLD is a development
benchmark. The reported means summarize three separately evaluated seeds.

The [September 25 release](FROZEN_MODEL_20260925.md) and its
[historical pointer](../models/archive/asymmetric_hopfield_20260925.json) remain
available with their original artifacts.
