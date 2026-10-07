# Frozen single-checkpoint MIL recovery

**One checkpoint per prediction. Ensembles are excluded.**

The [frozen pin](../../../../archive/configs/frozen_direct_mil_expanded_recovery_2026-09-29.json) contains exactly one model and one candidate. Receipt SHA256: `4a84ac881c1d676c8a131e98064612b240f4748a6718c31feb175a319d0a2d5f`.

- Teacher seed: `123462`; student seed: `123461`.
- Validation PD: **0.6618769705543432**; HOLD PD: **0.6187593159508893**.
- The same teacher's three independently evaluated student seeds average HOLD **0.6169795699843027**. A mean of scores does not average predictions.
- This checkpoint leads validation within the final nine-model teacher/student seed comparison. Across all tested teacher formulations, HOLD remains a development selection criterion; the higher-validation raw-anchor alternative is documented in the historical ledger.

Population remains historical treated cells/current 5-MAD-QC controls, with 1703 FIT / 82 validation / 272 test perturbations and 5000 genes. Inference uses response gain 1.5, saved learned temperature ×1.0 and frozen shift ridge 100. Keep the donor ordering, gene ordering, response transforms and normalization arrays exactly as saved. Do not retrain, refit preprocessing, refit the shift, or recalibrate during restoration.

The model and its policy were already trained, calibrated and independently replayed before this selection. No new training occurred. The selected checkpoint's original prediction files are authenticated by SHA256 when generating the pin.

Viper bucket `mantra-mlfg-prod-uscentral1-8e7a`, prefix `viper`, owner `pvd232`, workspace `rico_rebuild`:

- Freeze: `0e96e03e6a1acbc74663289b30d7fb78aba39db986f1abb3aad0ea52f1f8f281`, logical prefix `experiments/direct_mil_press_graph/36568672547/`.
- Training: `149b43de63b133687666db6cf9e0797692ffce5cd91432796bbd3966332ada1f`, prefix `experiments/direct_mil_press_graph/36568073820/`.
- Expanded input frame: `c995501214e253de705514757da20efb4ae19034bfc0fec55946e5ce50b9fb88`, prefix `experiments/direct_mil_press_graph/36560927982/expanded/`.

The pin records each required artifact's own snapshot path and SHA256. Numerical source revision is `a20374da27d695a270052c007005c26cab663135`. [Verification run 36568672547](https://github.com/pvd232/rico-rebuild/actions/runs/36568672547) replayed the saved single-model predictions exactly. Its historical archive also contains ensemble comparisons, which remain provenance only. New candidate generation omits ensembles.

The 0.620 target remains unmet. The original production pointer is unchanged. Full gradients, norms, unsuccessful hypotheses, and magnitude/HGNC-family error profiles remain in [RESULTS.md](RESULTS.md).
