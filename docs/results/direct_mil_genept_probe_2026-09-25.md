# GenePT minimal information probe — 2026-09-25

[Successful Actions run](https://github.com/pvd232/rico-rebuild/actions/runs/36149256095).
Implementation commit: `4d86e3c4b1c745272471f747e0248549a7191974`.

| Arm | TUNE Pearson Delta | HOLD Pearson Delta | HOLD change vs baseline |
|---|---:|---:|---:|
| Baseline | 0.3477066417 | 0.5726365770 | — |
| Correct gene descriptions | 0.3479029085 | 0.5730347863 | +0.0003982093 |
| Shuffled descriptions | 0.3467660220 | 0.5727826296 | +0.0001460526 |

Correct text was selected on TUNE before HOLD was opened. Correct versus shuffled text HOLD difference: +0.0002521567; paired perturbation bootstrap 95% interval [-0.0020394, +0.0024910]. Correct text versus baseline interval: [-0.0014208, +0.0021694]. These intervals do not include training-seed uncertainty.

Decision: no promotion. The measured positive change is too small and uncertain to justify adding text input to the final frozen model. This test does not rule out text-conditioned graph learning or other training budgets; it does not provide evidence to undertake a broad text architecture sweep.

## Matched experiment

Frozen official GenePT text-embedding-ada-002 embeddings of NCBI descriptions were row-normalized, projected by a FIT-only PCA64, and standardized with FIT statistics. The new 64 features were appended to the existing Family64+PPI112 student descriptor.

All three arms used the same 240-input architecture and the same copied original 176-input initialization, with zero initialization for the added text weights. Baseline received zero text; real text received the correct mapping; shuffled text permuted covered genes independently within each split, preserving the missing-data mask and per-split feature distribution. No shuffle fixed points occurred.

All arms used the same frozen teacher keys, raw coefficient memory, eight-epoch schedule, seed, optimizer and coefficient MSE + .2 coefficient correlation + cosine identity objective. Existing training T=.06/FW=0 and inference T=.20/FW=4 were kept fixed. The teacher, PPI and response SVD were reused without retraining/recomputation. All scores are Step02.

Baseline parity differs from the previous audit by less than 1e-10. Source/feature/checkpoint hashes, PCA transform, models, prediction arrays and per-perturbation scores are saved at:
`/home/machina/rico-controlstate-stopping-experiment/genept_text_probe/36149256095-1`.

## Source and coverage

Official source: https://zenodo.org/records/10030426
Archive MD5: `eabb1f71dfb3580f5855ff0d3217c715`.
Archive SHA256: `3f4b1971c1fc80875a699244cf467cd414b1b8883620726da55ef8c28603a20d`.
Prepared input SHA256: `e51d8f890300ceb4c347e235fc4bd4129e37a70c3bfde294e8a2451f0191c8c5`.

Exact case-insensitive symbol matching, without inferred aliases:
FIT 1387/1427 (97.2%); TUNE 345/357 (96.6%); HOLD 268/273 (98.2%). Missing descriptions received zero text features. The published embeddings were downloaded; no new language-model embedding calls were made.
