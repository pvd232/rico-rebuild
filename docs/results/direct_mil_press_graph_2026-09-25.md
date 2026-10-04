# Direct-MIL targeted representation tests — 2026-09-25

The graph plus GenePT candidate ranked first on TUNE and reached **0.574379 HOLD Pearson Delta**, versus **0.572637** for the matched baseline. The gain is **0.001742**; the gap to 0.62 remains **0.045621**. The isolated Family64 PRESS correction should be rejected.

These are Step02 scores. They should not be mixed with Step03 or historical scores from different stacks.

| Model | TUNE Pearson Delta | HOLD Pearson Delta | HOLD change |
|---|---:|---:|---:|
| Baseline | 0.347707 | 0.572637 | 0.000000 |
| Family64 PRESS query | 0.346819 | 0.567711 | -0.004926 |
| KNN–PPI–GNN | 0.348100 | 0.573854 | 0.001217 |
| KNN–PPI–GNN + GenePT | 0.348262 | 0.574379 | 0.001742 |

All arms use the frozen 210-dimensional response decoder, saved teacher keys, the same train/inference retrieval settings, the same student seed and shuffles, and eight training epochs. No hyperparameter sweep was performed. Both panels saved their TUNE selection before opening HOLD truth. The graph panel selected graph plus text.

## Family64 diagnostic

The exact baseline descriptors were reconstructed with zero maximum error on every split. Fixed-design ridge leave-one-out predictions were computed with PRESS and checked against explicit row deletion fits. The response SVD, source scaling, output scaling, teacher, and donor keys remained fixed.

Mean response-coordinate row correlation fell from **0.734922 in-sample** to **0.353799 under PRESS**; the corresponding TUNE correlation was **0.335427**. These are descriptor diagnostics, not gene Pearson Delta. PRESS query feature RMS was 0.565049 versus 1.0 originally.

This establishes substantial own-response influence in the FIT descriptors. Replacing only the student's FIT query Family64 block reduced HOLD by **0.004926**, with a paired perturbation bootstrap 95% interval **[-0.009502, -0.001179]**. It does not establish that a consistently cross-fitted teacher and full stack would fail. This intervention is fixed-basis ridge target exclusion, not full pipeline cross-validation.

## Graph intervention

The recovered sequential operator uses Family64 cosine KNN16 at temperature 0.18, PPI spectral cosine top4 with positive weights raised to 0.35, and two residual message steps with a shared learned 64×64 transform and initial mixing 0.38. Known FIT responses remain fixed anchors. Each training query's response is hidden at every occurrence in its two-hop graph and excluded from every proxy's donor set. TUNE/HOLD responses are never graph seeds.

The 64-dimensional graph output is appended to the current 176-dimensional student input and trained through the existing coefficient MSE, coefficient correlation, and identity loss. The graph plus text arm adds a learned projection of fixed GenePT features to unknown-node seeds. The message transform and text projection both changed during training.

This preserves the historical graph operator while adapting it to the current Direct-MIL stack; it is not an exact replay of the historical pipeline. Shared Family64 and the auxiliary response projection remain FIT-trained.

HOLD paired perturbation bootstrap intervals:
- Graph versus baseline: **+0.001217**, 95% interval **[-0.000280, +0.002848]**.
- Graph plus text versus baseline: **+0.001742**, 95% interval **[+0.000004, +0.003502]**.
- Text increment within the graph: **+0.000525**, 95% interval **[-0.000393, +0.001382]**.

The total graph-plus-text gain is small and its interval barely excludes zero. The incremental benefit of text is unresolved. These intervals condition on one training seed and do not measure seed variance. HOLD has been inspected in earlier development rounds; it is not an untouched final test.

## Reproducibility and freeze recommendation

The candidate checkpoints and exact input identities are preserved. Reject the PRESS-only change. Graph plus text is the candidate to retain from this targeted round, but these results do not support a claim of 0.62 or a robust advantage from text. The production freeze is not changed by these experimental commits.

The 16 required input files (189,019,328 bytes) are pinned in a verified ViperCloud snapshot: `9d7c26c977a1438fa36926a6c0fdf96649bc622ea421a574230d8a4aba4e2e7f`, bucket `mantra-mlfg-prod-uscentral1-8e7a`, owner/workspace `pvd232/rico_rebuild`. The committed restore workflow uses the manifest and verifies every file.

Original runs: [Family64 PRESS](https://github.com/pvd232/rico-rebuild/actions/runs/36150667717), [graph and graph plus text](https://github.com/pvd232/rico-rebuild/actions/runs/36151406822). The initial queued graph workflow was cancelled before execution to restore the historical FIT-anchor behavior. [New L4 verification](https://github.com/pvd232/rico-rebuild/actions/runs/36152587044) restores cloud inputs and reruns both panels on `mantra-rico-l4-regular-2`.
The new-L4 replay completed on the actual hostname `mantra-rico-l4-regular-2` (GitHub runner ID 22), using Python 3.13.15, Torch 2.14.0+cu130 and CUDA 13.0. All ten TUNE/HOLD metric comparisons matched the first L4 **exactly (maximum absolute difference 0.0)**. This is hardware/runtime reproducibility, not another independent training seed.

The exact runtime is pinned in Viper revision `4faa1c22ec5f42576a6785be664e8bfec23031ce11f97ef5b01331badb813cad`; the archive is 3,466,121,276 bytes with SHA256 `fa0602f59613034dad3446cb0d9cb64f177951fa4069a44b4d73a651690b5a26`. The verified result snapshot `3e75b8a1199d466c45c0cdbe52c2694e821a31570fbe6e3c1eaa0c3c7c684edf` contains 30 files (55,445,961 bytes), including checkpoints, predictions, diagnostics, code and cloud input identities. Every cloud file was verified. Actions attempt 2 completed successfully.
