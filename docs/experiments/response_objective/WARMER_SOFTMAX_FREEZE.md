# Frozen warmer-softmax presets

The user explicitly adopts the training_warmer recipe on both split protocols.
This supersedes the validation-selected defaults from finishing run 36343324983.
It is a discretionary research selection after validation and test results were
visible, not the automatic validation winner or independent held-out confirmation.
No retraining or new hyperparameter search is performed for this adoption.

Both versions: query Family64 only; donor observed-response decoded-white keys
only; KL plus MSE at initial FIT gradient ratio 0.10; teacher multiplier 1.4;
training softmax temperature 0.065; shift scale 1.0. Checkpoints, donor banks,
FIT transformations and selected retrieval policies remain split-specific.
The training temperature is not a replacement for the saved inference policy.

| Split | Mean validation PD | Canonical test PD | Mean test PD |
|---|---:|---:|---:|
| Original 1427/357/273 | 0.339678213 | 0.569783742 | 0.569913020 |
| Expanded 1703/82/272 | 0.641199144 | 0.595914155 | 0.595236871 |

The original mean is 0.570 when rounded to three decimals, not >=0.570000.
All metrics are the canonical RICO CP10K/log1p/global-control assay.
Prior validation rankings and research history are preserved without alteration.

The current index is configs/frozen_asymmetric_hopfield_split_presets_2026-09-27.json.
An acceptance copy and replay script are in provenance/response_objective/
paired_finishing_pass/warmer_softmax/. The model source is Viper snapshot
40091d20314be7cbaaadb1c76be7877060b780af7d19d1c988ec81ef3af43ea7.

## Completed replay and pipeline check

Actions run `36345943162` at `94395ee` completed on `mantra-rico-l4`. Twenty focused/invariant tests passed. All six selected checkpoints were downloaded from Viper and authenticated; all 12 validation/test prediction matrices replayed exactly, including the saved key transforms and numerical loss contracts. No training was repeated.

The acceptance, executable verification and evidence are verified in Viper snapshot `89fa0f0ca6c0ed5f492455824548a436d4d9b0ad29dca43421f050c75df65dd7`, referencing the unchanged trained-model snapshot `40091d20314be7cbaaadb1c76be7877060b780af7d19d1c988ec81ef3af43ea7`. The current config hash matches the replay record exactly.

The overall workflow completed successfully using mandatory Viper persistence. The optional tiny GitHub artifact-upload probe still received the storage-quota error after cleanup; its `continue-on-error` status must not be mistaken for successful upload. The run artifact API contains zero artifacts. GitHub's storage accounting can take 6–12 hours to refresh. This is an upload-accounting limitation, not loss of Actions, terminal or GPU execution access.

The separate cleanup archived and removed 59 older artifact ZIPs, freeing 12.50026 GiB while preserving all workflow/run history and logs. The raw archives and name/run/hash crosswalk are verified in Viper snapshot `ced5be32f8ec99cfb18b36a1f56237446ea485b9cd485c0e08e4bcb0398ee695`. The post-cleanup repository inventory is 221 artifacts totaling 59.15 MiB. See `provenance/maintenance/github_artifact_cleanup_2026-09-27/` for exact deletion receipts and recovery instructions.
