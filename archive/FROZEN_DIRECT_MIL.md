# Frozen Direct-MIL full240 / balanced304

Approved baseline: **three-student-seed mean HOLD PD 0.5910804841**, with teacher seed 123460 fixed. Canonical student seed 123460 scores **0.5901421284**. This mean is not an ensemble or a promoted best seed. The 0.595 target has not been reached on the original MIL split.

Entry: [models/direct_mil.json](models/direct_mil.json). The independent Hopfield pointer remains in `models/asymmetric_hopfield.json`.

The selected stack uses the full240 FiLM teacher (Family64 + interaction112 + Control64), 25 teacher epochs, a fading measured-response anchor, spectral-G/GenePT student, the full176 biological C304 learned scorer with learned Family/interaction balance, coherent 20% donor withholding, exact reconstruction auxiliary loss, and 16 student epochs. Grouped ridge remains upstream. Teacher and student are trained in stages. Gain 1 and shift ridge 10000 are frozen.

Scores use RICO CP10K/log1p/global-control Pearson delta, historical treated cells and current controls, on 1427 FIT / 357 TUNE / 273 HOLD. The development HOLD has been inspected repeatedly. Evaluation against the pinned Hopfield current-QC treated population changes the canonical score to 0.5780191211; these two population scores must be labeled separately.

The L4 release audit authenticated the inference bundle, replayed FIT/TUNE/HOLD predictions with **maximum error 0**, and installed the frozen bundle at `/home/machina/rico-controlstate-stopping-experiment/direct_mil_balanced_serving/20260929-full240`. The `current` symlink and `active.json` select it. This is catalog CLI inference, not an HTTP service.

Run `/home/machina/rico/.venv/bin/python /home/machina/rico-controlstate-stopping-experiment/direct_mil_balanced_serving/current/predict.py --split hold --out predictions.npz`.

[Release receipts](archive/provenance/direct_mil_release/2026-09-29) record hashes, deployment and replay verification. Successful audit: [36559824105](https://github.com/pvd232/rico-rebuild/actions/runs/36559824105). The strict733 and expanded1703 comparisons use the same 82 validation / 272 test membership and are separate fresh fits of this fixed architecture, never relabeled original checkpoints. Their contract is `configs/direct_mil_external_split_contract_2026-09-29.json`.

The external split benchmark is complete. Three-student-seed mean test PD is **0.612084878** for strict733 and **0.614178125** for expanded1703 on the frozen MIL population; the authoritative definition is historical treated cells plus current 5-MAD-QC controls. Both use the same 82 validation and 272 test perturbations. [Scores, error profiles and gradient diagnostics](docs/results/direct_mil_gap/external_splits/RESULTS.md) include all six students; every prediction replayed exactly.
