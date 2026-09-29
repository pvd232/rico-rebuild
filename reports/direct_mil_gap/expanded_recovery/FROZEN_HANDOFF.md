# Frozen expanded MIL recovery

The pinned candidate is in [`configs/frozen_direct_mil_expanded_recovery_2026-09-29.json`](../../../configs/frozen_direct_mil_expanded_recovery_2026-09-29.json). Its SHA256 is `ca128740c8e7e01de73a2ee3bc1ae057572ef5debdd5fdbb53c7eab5d6591f29`.

| Frozen candidate | Validation PD | HOLD PD |
|---|---:|---:|
| Nine-model ensemble | 0.661693328125446 | 0.6186169015852531 |
| Three-model ensemble, teacher 123461 | 0.6606929953142435 | 0.6184964357438812 |
| Three individual students, teacher 123461; mean of scores | 0.6593288680985914 | 0.617203787330995 |

These are development HOLD results. The target 0.620 was not reached. The original production pointer remains unchanged. The three-model ensemble provides nearly the same score with one-third as many student evaluations; latency was not benchmarked.

All three candidates use gain 1.5, saved learned temperature ×1.0, and shift ridge 100. Do not refit or recalibrate on restoration. The nine-model ensemble averages coefficients from three teacher seeds × three student seeds; it does not average PD scores. Preserve donor order, gene order, response transforms, predicted control state and normalization arrays from the hashed input assets.

Viper bucket: `mantra-mlfg-prod-uscentral1-8e7a`; prefix: `viper`; owner: `pvd232`; workspace: `rico_rebuild`.

- Frozen numerical assets: snapshot `0e96e03e6a1acbc74663289b30d7fb78aba39db986f1abb3aad0ea52f1f8f281`, logical prefix `experiments/direct_mil_press_graph/36568672547/`.
- Full training receipts and teacher checkpoints: snapshot `149b43de63b133687666db6cf9e0797692ffce5cd91432796bbd3966332ada1f`, prefix `experiments/direct_mil_press_graph/36568073820/`.
- Original expanded input frame: snapshot `c995501214e253de705514757da20efb4ae19034bfc0fec55946e5ce50b9fb88`, prefix `experiments/direct_mil_press_graph/36560927982/expanded/`.

The pin lists checkpoint, teacher-key, input, shift and prediction SHA256 values. Restore each asset from its own snapshot, authenticate it, and retain its original relative path. Inference needs saved teacher keys; teacher cells and truth are needed only by the existing replay/evaluation harness.

Numerical source revision: `a20374da27d695a270052c007005c26cab663135`. The verified runtime uses the existing L4 virtual environment, deterministic CUDA configuration, and the pinned PyG dependency directory from the freeze workflow.

Authenticated Actions run [36568672547](https://github.com/pvd232/rico-rebuild/actions/runs/36568672547) restored every selected checkpoint in a fresh process and replayed all ten frozen candidate policies with **exact prediction error 0.0**. The replay phase is:

```bash
/home/machina/rico/.venv/bin/python -m rico.experiments.direct_mil_recovery_freeze verify \
  --parent /home/machina/rico-controlstate-stopping-experiment/direct_mil_expanded_recovery/36568073820-1 \
  --out /home/machina/rico-controlstate-stopping-experiment/direct_mil_recovery_freeze/36568672547-1
```

Run through the authenticated GitHub Actions environment on `mantra-rico-l4`, with the source revision and environment above. This verifies existing artifacts; do not use the calibration `run` phase to restore a model. The current freeze workflow starts a new calibration when dispatched and is intentionally manual only.

The reporting commit corrects a legacy `teacher_fixed` metadata field; it does not change these frozen weights, predictions or historical receipts. Teacher conditions are recorded per member in the pin. Model gradients and reliability weights used FIT only. Policy selection used validation, with the authorized HOLD tie-break within 1e-5. Architecture and ensemble leaders are explicitly selected using development HOLD.

The full outcome ledger, unsuccessful hypotheses, gradients, magnitude profiles and overlapping HGNC-family profiles are linked from [RESULTS.md](RESULTS.md).
