# Requested donor withholding and calibrated ridge combination

The current fresh research recipe now uses donor withholding20% with reconstruction ridge0.01 and auxiliary weight0.1. This is an actual combined training run; the ridge change would be inert with the auxiliary off. Full128 fading anchor and teacher15/student32 endpoints are retained.

| Variant | Mean HOLD | Mean TUNE |
|---|---:|---:|
| Retained donor-only reference | 0.578800744 | 0.349061660 |
| Donor withholding plus ridge0.01 reconstruction | 0.578820268 | 0.349031835 |

Paired mean HOLD change: +0.000019524; paired mean TUNE change: -0.000029825. HOLD improves in 3/4 pairs, TUNE in 0/4. These are two teacher seeds by two student seeds, not an ensemble. The combination has not received a third-teacher confirmation. HOLD remains adaptive development data.

| Teacher seed | Student seed | Donor-only HOLD | Combined HOLD | HOLD change | TUNE change |
|---|---|---:|---:|---:|---:|
| 123460 | 123460 | 0.579076869 | 0.579120057 | +0.000043188 | -0.000011786 |
| 123460 | 123461 | 0.579228786 | 0.579252267 | +0.000023481 | -0.000051229 |
| 123461 | 123460 | 0.578489583 | 0.578524016 | +0.000034434 | -0.000012611 |
| 123461 | 123461 | 0.578407739 | 0.578384730 | -0.000023010 | -0.000043672 |

All teacher/student/metric states were freshly initialized. Newly trained teacher-key hashes and fixed input tensor hashes match the donor-only reference exactly. Historical model metrics are read only after training for comparison; historical models provide no supervision. The auxiliary uses the ordinary full FIT graph, while the retrieval/alignment branch uses masked donors and graph inputs. At deployment the model uses complete FIT memory and the original graph; the auxiliary decoder is absent.

## Loss magnitudes

| Epoch | Alignment | Reconstruction MSE | Weighted reconstruction MSE | Weighted ridge | Alignment gradient | Reconstruction gradient |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.996651351 | 0.940182874 | 0.094018287 | 0.001959798 | 0.621532261 | 0.005641441 |
| 16 | 0.232346863 | 0.899805261 | 0.089980526 | 0.002982263 | 0.228747834 | 0.005651111 |
| 32 | 0.203505293 | 0.894461631 | 0.089446163 | 0.003146912 | 0.231831152 | 0.006229680 |

Gradient probes use fixed128 queries; actual auxiliary updates use full FIT. The actual auxiliary objective includes both weighted MSE and weighted ridge. Teacher losses are also logged every epoch.

## Receipt

- [Successful run](https://github.com/pvd232/rico-rebuild/actions/runs/36406851396); executed source `0b66024225a3175920ee51f29c271c2263f5d811`.
- Cloud revision `b54eb8136b25f1f39e6dd78cb7b707baaf40a8eecf3d8b9f84bdf7657ed4f0c4`.
- 20 checkpoints replayed; maximum error 0.0; 140 cloud files verified.
- [Current fresh research configuration](../configs/direct_mil_fresh_research_go_forward.json). Its representative checkpoint uses the fixed conventional teacher/student seed123460. It also lists every endpoint and exact checkpoint/key hashes.
- [Detailed receipt](donor_ridge_combined_20260928/receipt.json), [student losses](donor_ridge_combined_20260928/student_loss_trajectories.csv), [teacher losses](donor_ridge_combined_20260928/teacher_loss_trajectories.csv).
- The older frozen checkpoint receipt remains an immutable historical artifact. The current fresh research configuration above is the recipe for this experiment stream.
- [Ranked next experiments](DIRECT_MIL_NEXT_STACK_EXPERIMENTS_2026-09-28.md).
