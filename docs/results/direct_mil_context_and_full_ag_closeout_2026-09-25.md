# Context repairs and full AlphaGenome: completed phase

**Retain the existing Control64 reference. No experimental model earns promotion. The 0.62 Pearson Delta target remains unmet.** The agreed sequence is complete: frozen-checkpoint diagnosis, two isolated three-seed training repairs, the selected mechanism with full AlphaGenome inputs, and a final functional context-use check. Nine new fits were run on the dedicated L4. All four Actions workflows, fresh replay gates and cloud publications succeeded.

| Model | Mean TUNE | Mean HOLD |
|---|---:|---:|
| Existing Control64 reference | **0.347858** | **0.574710** |
| Heterogeneous sparse + AdaPert losses | 0.329995 | 0.549995 |
| Deterministic sparse training | 0.329324 | 0.551082 |
| Frozen original alignment projector | 0.330658 | 0.551896 |
| Full AG under frozen alignment | 0.271790 | 0.458865 |

Frozen alignment was selected on TUNE at epoch 8, winning two of three paired seeds against its own AdaPert-loss control. Its HOLD gain was +0.001901, with descriptive 95% interval [−0.003915,+0.007284]. Deterministic selection also had a small positive paired mean, but neither repair's crossed interval excludes zero. The current reference remains approximately 0.02281 HOLD ahead of the best new raw-prior model. That reference retains the legacy Family64/PPI student inputs plus predicted Control64; this phase has not established a comparably strong fully unified replacement.

## What the experiments identify

**The graph itself has not collapsed.** Canonical sparse node representations retain centered stable rank 8.87 and centered energy fraction 0.869 after four GNN layers. Most loss of perturbation-specific variation occurs during semantic selection and pooling. The original sparse score matrix assigns 99.92% of its softmax-relevant variation to fixed node popularity, and only about 0.08% to query-by-node interaction.

**The learned alignment target did collapse.** Its centered stable rank fell from 6.3–7.4 to about 1.004; mean target cosine became 0.9948–0.9953. Its loss was connected to the encoder and selector, so a disconnected gradient does not explain the finding. Freezing the exact initial response projection prevents this particular degenerate solution, but that preservation is imposed by construction and is not sufficient evidence of useful conditioning.

**The repairs leave context only weakly used.** The final diagnostic replaces all node contexts by their FIT mean and then recomputes both query and FIT-donor identities. All baseline fields and the saved diagnostic results replay exactly.

| New model | Mean TUNE change from context replacement | Mean HOLD change |
|---|---:|---:|
| Deterministic sparse | −0.00000245 | −0.00001993 |
| Frozen alignment | −0.00001900 | −0.00001892 |
| Full AG | −0.00024861 | −0.00021012 |

These are aggregate effects, not claims that every row is identical. For frozen alignment, per-seed coefficient Frobenius changes are 0.00107–0.00168 relative to baseline. Query-interaction fraction increases to 0.228%–0.386%, while only 0.0124%–0.0280% of pooled context energy is centered variation. The intervention remains nearly score-neutral despite the target-map repair. The small score gains therefore do not establish recovery of useful AdaPert-style conditioning.

With `c_p` close to a common context, the implemented identity behaves approximately as

\[
z_p=\operatorname{LayerNorm}(h_p+W_c c_p)
\approx\operatorname{LayerNorm}(h_p+W_c\bar c).
\]

The direct node representation, predicted Control64 and frozen readout can sustain prediction while perturbation-specific context contributes little. This supports investigating competition between prediction paths; it does not by itself prove that removing the final node addition would improve transfer. Internal GNN residuals and the final addition around context are different mechanisms.

**Full AG is a substantial negative result under this implementation.** All 138752 coordinates were used, with correct existing log1p handling, complete coverage, finite inputs, FIT-only normalization and exactly paired shared initialization/RNG. Four modality adapters retained the same 32D outputs, with all graph, GenePT, control, loss and readout settings fixed. The AG arm selected epoch 16 and lost 0.05887 TUNE in all three seeds; HOLD loss 0.09303 had descriptive interval [−0.11070,−0.07570].

The full learning curve is especially informative. Mean FIT leave-one-out coefficient correlation improves from 0.636 at epoch 8 to 0.697 at 16 and 0.723 at 32, while TUNE gene Pearson stays near 0.270–0.272. These are different metrics, so compare their trends rather than subtracting them. More training substantially improves FIT reconstruction without recovering transfer. This is not an ingestion failure, a dead optimizer, or evidence that every possible AG representation is unhelpful. It is a failed full-track MLP initializer in our particular fixed-decoder MIL adaptation; its input mismatch, inductive bias and regularization remain possible contributors.

## Implementation and evidence boundaries

The corrected heterogeneous relation gate, selected-node summation, GenePT conditioning and declared sparse-gradient estimator remain explicit components of our adaptation. Fixed teacher keys, response memory and decoder, the final direct-node addition, fixed-projector repair and chosen loss coefficients are not a claim of reproducing the full canonical AdaPert/TxPert systems. No author-side bug was copied merely for fidelity.

Source and integration reviews passed before each run. All 24 repair-stage checkpoints and 12 AG-stage checkpoints replayed every prediction field with zero maximum error. The earlier diagnosis verified 183 prediction files; the final follow-up replayed all nine new selected models and their geometry/score statistics. Training and feature tensors stayed on GPU; there was no new cell-level ingestion. Repair fit loops totaled 479.52 seconds and AG loops 277.38 seconds. Full AG first-backward allocation peaked at 2.962 GiB.

HOLD has been observed during development. All model/epoch choices were frozen from TUNE before each new HOLD scoring step; the reported intervals are descriptive and omit selection uncertainty. No production model, frozen teacher, decoder, correction or input asset was changed.

## Completed runs and durable snapshots

| Stage | Actions run | Source commit | Viper snapshot |
|---|---|---|---|
| Frozen context diagnosis | 36180141665 | 6f5559847780967199104849b314707f0e612610 | 25cebf7d1ae76b67040e45a5f1d57bf53dec09e1aed5682512dfaa4ce5aef675 |
| Isolated repairs | 36181252815 | 895e8247ec6471c0f2b4bc5670bd19703e26c4bc | ff5091c5f594e6bc5913aa644761575d2a5a847773a9ffe0092fe82d6aba3e87 |
| Full AG comparison | 36182255582 | 895e8247ec6471c0f2b4bc5670bd19703e26c4bc | 5199ed08df35358ac97b0c72924d2631e5249f740ece179aaf9d56d656d24d63 |
| Final context-use replay | 36183063075 | 91cda2eb637c52dc5c47d6be738b73086f3c53c7 | 5a4fcfff117444f4ef5e717d5e182c107437dca4612c0ac09a3de559f9471c67 |

Every cloud file was verified. The final follow-up snapshot contains 34 files and 1097927 bytes, with six raw-repair and three AG-model replay receipts. Detailed source hashes, per-seed results, uncertainty, normalizers and source manifests accompany the phase reports in Git and the snapshots above.

**Freeze decision:** preserve the existing reference as the leading candidate; do not replace it with these graph variants. This is a no-promotion result, not a completed 0.62 model or a claim that context degeneration is solved.
