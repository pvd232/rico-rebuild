# Recovered clean asymmetric Hopfield — start here

**Approved model: canonical HOLD Pearson-Delta 0.5711695111; three-seed mean 0.5706092076.**
Corrected PPI, repaired GRN, step-1500 control state, and the exact MIL-shared Family64
remain unchanged. No legacy-prior rollback or HOLD-based seed switch was used.

Stable entry: [models/asymmetric_hopfield.json](../../models/asymmetric_hopfield.json).
Exact configuration: [models/asymmetric_hopfield_clean.json](../../models/asymmetric_hopfield_clean.json).
Immutable release tag: `asymmetric-hopfield-clean-recovered-20260925`.

## What recovered performance

The Hopfield-specific FIT memory-key response block is scaled by **0.2 instead of 0.8**.
Family64 retains adapter scale 1.4. The canonical identity artifact supplied to MIL
is not changed. The encoder is retrained on FIT using the unchanged coefficient-neighborhood
KL objective, optimizer, learning rate, weight decay, training temperature and target temperature.
The sweep permits 180 updates, but the selected checkpoints occur at epochs 50/30/30;
extending the original recipe from 90 to 180 updates alone produces exactly the same baseline result.
There is no new graph, value head, auxiliary loss, PPI score bonus, Family64 score bonus,
Step03 correction, or ensemble in the selected configuration.

Canonical seed **123457**, epoch **50**, `adaptive_moderate` retrieval,
requested top-k **1600**, capped to the **1,427 FIT donors**.
Temperature: `0.04 + 0.26 * sigmoid(25 * (0.70 - maximum_similarity))`.
The input is still Q=`[0,0,Family64]`, K=`[0,observed FIT Response64,Family64]`,
with one shared 192→384→384→128 encoder. The memory-key SVD input is
`control_coefficients_fit`; donor-KL supervision uses the distinct `coefficient_targets_fit`.
The saved response basis is not recomputed. TUNE and HOLD use the same permitted
predicted-control/predicted-gene-shift path. MIL weights and upstream artifacts are unchanged.

| Seed | Clean baseline HOLD | Recovered HOLD | Recovered TUNE |
|---|---:|---:|---:|
| 123457, canonical | 0.5679823375 | **0.5711695111** | 0.3360549872 |
| 123458 | 0.5703031811 | 0.5718389555 | 0.3374422817 |
| 123459 | 0.5687045999 | 0.5688191562 | 0.3371328059 |
| Mean, not ensemble | 0.5689967062 | **0.5706092076** | 0.3368767003 |

The canonical gain is **0.0031871736**; the three-seed mean gain is **0.0016125014**.
Every seed improves, although seed 123459 individually remains below 0.57.
Configuration selection used mean TUNE across the three fixed seeds. Checkpoints and
retrieval settings used TUNE within each fit. HOLD was scored only after the complete
ranking and all predictions were frozen; it remains a repeatedly inspected developmental benchmark.

## Executed, verified, and pinned

Training run **36150356110** evaluated **25 configurations × 3 seeds = 75 fits**.
All clean-baseline weights and selected policies reproduced exactly before comparison.
All **150 TUNE/HOLD prediction matrices** replayed exactly in a fresh process, with independent
NumPy float64 score checks. The complete [score table](asymmetric_clean_recovery_scores.md)
includes every configuration, not only the winner.

Freeze run **36151196787** exported only the selected model and three replication checkpoints,
without retraining or reselection, and again reproduced all **six exported prediction matrices** exactly.
Source files, PPI, GRN, Family64, control state, predicted controls, response bundle and shift remain pinned.
The selected capsule has **43 verified Viper Cloud files** in `pvd232/rico_rebuild`:

- Revision: `c06f4305dd61f810f001de542b6d00b427b9c01745dc08d55e2a23e31a52445e`.
- Model prefix: `models/asymmetric_clean_recovered/36151196787/`.
- Freeze manifest SHA256: `0d7e85304cee1bec96f263e081f37319e0588aefc65c0dee57aea4db18f1bac7`.
- Actions mirror: `10870889668`, `asymmetric-clean-recovered-36151196787` (90-day retention).

[Selected freeze](../../archive/provenance/asymmetric_clean_recovery/frozen/frozen.json),
[selection receipt](../../archive/provenance/asymmetric_clean_recovery/frozen/selection.json),
[replay receipt](../../archive/provenance/asymmetric_clean_recovery/frozen/verified.json),
[cloud reference](../../archive/provenance/asymmetric_clean_recovery/frozen/cloud_snapshot.ref.json), and
[full campaign provenance](../../archive/provenance/asymmetric_clean_recovery/campaign/experiment_spec.json).
The campaign is separately pinned and linked from the selected capsule. Execution is
standalone GitHub Actions, pinned in Viper Cloud; it is not labeled native Viper-stage training.

## Restore and use

```bash
git checkout asymmetric-hopfield-clean-recovered-20260925
gh run download 36151196787 --repo pvd232/rico-rebuild \
  --name asymmetric-clean-recovered-36151196787 --dir /absolute/path/clean-hopfield
```

From the tagged checkout:

```python
from rico.domain.asymmetric_hopfield import load_clean_asymmetric
model = load_clean_asymmetric('/absolute/path/clean-hopfield', seed=123457, device='cuda')
prediction = model.predict(clean_family64, predicted_control)
```

The factory pins the new manifest and checks source/runtime hashes. Legacy broken-prior
and wrong-key capsules are rejected. The old correctly repaired 0.567982 capsule remains
readable for historical reproduction but is no longer the preferred model. No response
truth is needed by ordinary inference. L4 and recorded precision settings define bitwise replay;
identical bits are not promised across different numerical environments.

The step-1500 control solve still records `converged=false`; no upstream solver result was
changed or relabeled. Historical defective-prior results and previous tags remain preserved,
not approved fallbacks. Previous clean configuration: [history](../../models/history/asymmetric_hopfield_clean_before_recovery.json).
