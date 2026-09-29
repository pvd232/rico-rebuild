# Three-seed graph confirmation and identity-loss test — 2026-09-25

All 12 authorized new fits completed successfully on **mantra-rico-l4-regular-2**. The graph consistency gate passed. Reducing the identity-loss weight improved TUNE but harmed HOLD in all three seeds. Removing the identity penalty also harmed both mean TUNE and mean HOLD. This test does not support weakening the teacher constraint for deployment at the fixed eight-epoch budget.

Graph plus text retained a small HOLD gain across all three seeds, but the gain remains uncertain across perturbations. Its mean HOLD was **0.573130**, up **0.001069** from baseline. No tested configuration reached 0.62.

## Aggregate scores

These are Step02 Pearson Delta scores, with sample SD across three student seeds. The teacher, data split, graph construction, decoder and shifts were fixed.

| Configuration | Mean TUNE | Mean HOLD | HOLD seed SD | Paired HOLD change | HOLD seed wins |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.347694 | 0.572061 | 0.000535 | +0.000000 | 0/3 |
| Graph · λ=1 | 0.348191 | 0.572472 | 0.001276 | +0.000411 | 2/3 |
| Graph + text · λ=1 | 0.348144 | 0.573130 | 0.001100 | +0.001069 | 3/3 |
| Graph · λ=0.1 | 0.348807 | 0.570857 | 0.002013 | -0.001204 | 0/3 |
| Graph · λ=0 | 0.346246 | 0.569614 | 0.001111 | -0.002447 | 0/3 |

The original seed 123460 was replayed from pinned checkpoints. Seeds 123461 and 123462 varied the shared student initialization and minibatch order. The seed panel first compared baseline, graph, and graph plus text. Graph passed the predeclared gate: greater mean TUNE than baseline and positive paired TUNE differences in at least two of three seeds (observed: three of three).

Graph without text narrowly ranked first on mean TUNE in this stage: 0.348191 versus 0.348144 with text. Accordingly, the identity ablation ran on the graph variant, not the text variant. We tested weights 0.1 and 0 on each of the three seeds, reusing weight-1 controls. All fits used eight epochs with the same optimizer, learning rate, reconstruction and coefficient-correlation objectives, teacher keys, donor values, and train/inference retrieval settings. The shared graph parameters received nonzero task gradients.

## Selection, frozen artifact, and deployment decision

The predeclared mean-TUNE rule selected **graph with identity weight 0.1**. The configuration was selected and seed **123460** was fixed before HOLD truth was opened. Its canonical checkpoint scored **TUNE 0.348844742 / HOLD 0.572610619**; its mean HOLD was **0.570857100**.

That experimental selection remains recorded faithfully. It has been frozen and pinned in ViperCloud. A fresh process reloaded the selected checkpoint and reproduced both coefficient and gene predictions on TUNE and HOLD with **maximum absolute error 0.0**.

**Production is not promoted to this candidate.** After evaluating HOLD, we decline promotion because the candidate reduced HOLD in all three paired seeds. This is an explicit deployment decision based on the subsequent HOLD result; it is not presented as a TUNE-only decision. We do not silently replace the selected model with the HOLD-best graph-plus-text variant. The existing production freeze remains unchanged.

The graph-plus-text canonical seed remains **0.574378596 HOLD**. Its three-seed mean is 0.573129823; these are different quantities, and the seed was not chosen by HOLD. The experiment does not support claiming that the full-identity graph-plus-text model meets the 0.62 target.

## Interpretation and uncertainty

Identity weight 0.1 improved mean TUNE by 0.001113 versus baseline, yet lost 0.001204 on mean HOLD. Relative to the same graph at identity weight 1, its mean HOLD loss was 0.001615. Both lower identity weights lost HOLD against the full-identity graph in every seed. The observed TUNE improvement therefore did not transfer to HOLD. This establishes a ranking disagreement in this panel, not evidence by itself of leakage or a defective TUNE implementation.

Graph plus text beat baseline on HOLD in all three seeds and beat graph without text in all three. The mean incremental text effect within the graph was +0.000658. Descriptive crossed seed-and-perturbation 95% bootstrap intervals were:

- Graph plus text versus baseline: **[-0.000705, +0.002796]**.
- Text increment within graph: **[-0.000371, +0.001803]**.
- Graph identity 0.1 versus baseline: **[-0.004213, +0.001435]**.

These intervals use only three student seeds and a fixed teacher and split; they omit model-selection uncertainty. HOLD has been repeatedly observed during development and is not an untouched final test. The direction of the graph-plus-text gain repeated across seeds, but a robust population-level gain is not established.

## Every seed

| Configuration | Seed | TUNE | HOLD | Source |
|---|---:|---:|---:|---|
| Baseline | 123460 | 0.347706641 | 0.572636577 | reused, replay verified |
| Baseline | 123461 | 0.347945955 | 0.571577866 | new fit |
| Baseline | 123462 | 0.347430186 | 0.571969197 | new fit |
| Graph · λ=1 | 123460 | 0.348100214 | 0.573853881 | reused, replay verified |
| Graph · λ=1 | 123461 | 0.348909838 | 0.571339309 | new fit |
| Graph · λ=1 | 123462 | 0.347563662 | 0.572222839 | new fit |
| Graph + text · λ=1 | 123460 | 0.348261921 | 0.574378596 | reused, replay verified |
| Graph + text · λ=1 | 123461 | 0.348766365 | 0.572303785 | new fit |
| Graph + text · λ=1 | 123462 | 0.347402874 | 0.572707088 | new fit |
| Graph · λ=0.1 | 123460 | 0.348844742 | 0.572610619 | new fit |
| Graph · λ=0.1 | 123461 | 0.349148380 | 0.568658591 | new fit |
| Graph · λ=0.1 | 123462 | 0.348428961 | 0.571302089 | new fit |
| Graph · λ=0 | 123460 | 0.346525730 | 0.570896730 | new fit |
| Graph · λ=0 | 123461 | 0.347201217 | 0.568960312 | new fit |
| Graph · λ=0 | 123462 | 0.345009913 | 0.568984139 | new fit |

## Provenance

[Successful Actions run](https://github.com/pvd232/rico-rebuild/actions/runs/36155519741), job 108138979495; source commit `6240fc70898371d9da6ab8f945e273dd2c5d9092`. The workflow explicitly asserted the actual hostname before proceeding.

ViperCloud result snapshot: `caa5ec31d869c2283402439f7e9f5679dbcbe301a7d27381723b97efa029a941`, bucket `mantra-mlfg-prod-uscentral1-8e7a`, owner/workspace `pvd232/rico_rebuild`. All **84 files / 208,658,155 bytes** were cloud-verified, including every checkpoint and prediction, policy, selection, metrics, source-code copies, graph assets and fresh-process verification.

Selected checkpoint SHA256: `3d5f715e8a07376af84b22f2eab0f0aaed4c7ffef4301bf91025e73deca6c6ae`. Its Viper path is `experiments/direct_mil_press_graph/36155519741/selected.pt`.

The restore workflow verified the existing 16-file input snapshot. Source identities, prior canonical checkpoints, and implementation hashes are recorded in the manifest. Full machine-readable results accompany this report.
