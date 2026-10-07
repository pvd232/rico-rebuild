# Joint heterogeneous response graph — matched results

Full heterogeneous mean HOLD PD: **0.620143437**, +0.001721803 over the original Interaction112 baseline. Three independent students, fixed teacher 123460; no prediction ensemble.

Historical treated cells, current 5-MAD controls, expanded 1,703 FIT / 82 TUNE / 272 HOLD, 5,000 genes. RICO CP10K/log1p/global-control Pearson delta.

## Mean scores

| Architecture | Students | TUNE PD | HOLD PD | HOLD change vs original |
|---|---:|---:|---:|---:|
| Original Interaction112 baseline |3|0.661141237|0.618421634|—|
| Previous frozen residual GRN+DepMap+AG candidate |3|0.661306951|0.618535222|+0.000113589|
|Joint operator, Interaction112 only|3|0.663730848|0.619224017|+0.000802384|
|Joint operator, Interaction112+GRN+DepMap|3|0.663079906|0.620143437|+0.001721803|

The previous residual candidate used an eight-epoch frozen-backbone continuation. Its row is historical context, not a matched isolation of residual versus nonresidual parameterization. The current controlled comparisons use fresh 16-epoch students.

The full graph improves HOLD over the new Interaction112-only operator in all three seeds (mean +0.000919419). Interaction112-only leads mean TUNE by 0.000650942; this exceeds the predeclared 1e-5 tie band. Both improve TUNE over the original baseline. HOLD has been used during development, and this result is not an untouched-test or external-paper SOTA claim.

Both confirmed variants are retained as evaluated candidates. No production pointer was changed. Under the declared mean-validation policy, Interaction112-only is preferred; the full heterogeneous graph is the HOLD leader and exceeds 0.620.

## Canonical seed scores

| Student seed | Original HOLD | Joint Interaction HOLD | Full heterogeneous HOLD | Full minus original |
|---|---:|---:|---:|---:|
|123460|0.617087521|0.617735394|0.618852720|+0.001765200|
|123461|0.619516381|0.620487252|0.621562649|+0.002046268|
|123462|0.618660999|0.619449405|0.620014941|+0.001353942|

## AlphaGenome

Seed 123460: AG TUNE 0.662524545, HOLD 0.618846503. Increment over the same full graph: TUNE +0.000016785, HOLD -0.000006217. This is near-neutral and was not expanded into further seed or wrong-TF sweeps. The full graph's three-seed result does not include AG.

Eta ended at 0.070697; maximum logged edge multiplier 1.068058. All weighted final-probe eta gradients have the same sign; the alignment contribution is largest. Larger alignment gradients do not establish conflicting optimization.

## Initialization and comparison controls

- All arms had identical student/scorer/GenePT/graph-interface tensors and bitwise-identical initial queries at each seed. Named component RNG streams were isolated from construction order.
- The original zero graph-interface initialization was common to all arms. Inner graph, GenePT and AG gradients were zero on the first step and nonzero on the second, as expected behind the common zero graph interface.
- Relation value/self maps began as identities, with small nonzero attention/gate parameters, normalized relation mixing and the original 0.38 neighbor blend. No new LayerNorm or response-amplitude removal was introduced.
- AG/no-AG graph outputs were bitwise identical at eta = 0. AG modulation remains effective for singleton edges.
- Fresh legacy seed 123460 reproduced archived TUNE and HOLD predictions bitwise after the full training budget. Input order, donor masks and noise-RNG hashes agree across all compared arms within each seed.
- Direct masked-KNN and poisoned-response checks passed. Compact two-hop output and gradients matched an independent full-global-graph calculation; chunked output/gradient parity also passed.
- Teacher, population, prior assets, reconstruction loss, optimizer schedule and scorer were fixed. The complete FIT leave-one-out reconstruction was retained, with checkpointing only for memory management.
- Training gain 1 / shift ridge 10,000 / temperature multiplier 1 and inference gain 2 / shift ridge 100 / temperature multiplier 0.975 were explicitly held common. There was no calibration or checkpoint-selection sweep.
- Full heterogeneous trainable parameters: 465,541 versus 292,613 in the new Interaction112-only operator. This tests the complete relation-aware architecture; it does not isolate extra capacity from biological edge information or attribute a standalone lift to DepMap.

## Gradients and magnitudes

Across eight fits, largest total gradient L2 was 0.510259; 0 steps clipped at 5. No nonfinite or guard stops occurred. Largest full-heterogeneous graph RMS was 1.030592; largest GenePT-addition RMS was 0.108365.

Final FIT-probe means for the full heterogeneous graph; loss gradients include their actual training weights. Cosines compare combined coefficient/gene retrieval gradients against alignment gradients.

| Parameter group | Alignment L2 | Gene loss L2 | Total gradient / parameter norm | Retrieval–alignment cosine |
|---|---:|---:|---:|---:|
|GenePT|0.0225788|0.00202276|0.0158087|0.5211|
|graph_to_student|0.0275364|0.00180729|0.00732383|0.4026|
|layers/0/messages/activation_down|0.000771607|4.15157e-05|5.69172e-05|0.8210|
|layers/0/messages/activation_up|0.000549361|7.32693e-05|3.82504e-05|-0.2542|
|layers/0/messages/depmap|0.00987012|0.000758674|0.00069808|0.4547|
|layers/0/messages/interaction|0.00443131|0.000280682|0.000316279|0.5189|
|layers/0/messages/repression_down|0.000197816|1.96759e-05|1.41742e-05|0.1188|
|layers/0/messages/repression_up|0.000437676|2.2241e-05|3.12023e-05|0.2296|
|layers/0/messages/unsigned_down|0.000106816|7.72816e-06|7.88821e-06|0.5479|
|layers/0/messages/unsigned_up|0.000630464|5.02628e-05|4.6989e-05|0.6912|
|layers/1/messages/activation_down|2.32328e-05|1.67104e-06|1.75466e-06|0.5434|
|layers/1/messages/activation_up|0.000598817|7.26574e-05|4.19291e-05|-0.2235|
|layers/1/messages/depmap|0.00610552|0.000468025|0.000425084|0.4674|
|layers/1/messages/interaction|0.00202937|0.000159468|0.000143956|0.3740|
|layers/1/messages/repression_down|0.000210708|2.05088e-05|1.61672e-05|0.8917|
|layers/1/messages/repression_up|0.000261403|1.29777e-05|1.88235e-05|0.1514|
|layers/1/messages/unsigned_down|6.48169e-05|4.24827e-06|4.74919e-06|0.4758|
|layers/1/messages/unsigned_up|0.000733346|4.57451e-05|5.41909e-05|0.6536|

## Error profile

HOLD response bands use FIT-derived cutpoints, so their HOLD counts are unequal. Family groups overlap. These are descriptive profiles, not independent significance tests.

| Group | Perturbations | Mean HOLD PD | Mean change vs original |
|---|---:|---:|---:|
|FIT_response_Q1|15|0.405998|+0.000409|
|FIT_response_Q2|47|0.496182|+0.002326|
|FIT_response_Q3|102|0.586442|+0.002085|
|FIT_response_Q4|108|0.735661|+0.001298|
|HGNC:MicroRNA protein coding host genes|20|0.651859|-0.000262|
|HGNC:Mitochondrial ribosomal proteins|14|0.607275|+0.000058|
|HGNC:RNA binding motif containing|12|0.532825|+0.000007|
|HGNC:Spliceosomal C complex|11|0.696883|+0.001540|
|HGNC:Spliceosomal P complex|10|0.678949|+0.003180|
|HGNC:WD repeat domain containing|15|0.616970|+0.001736|

## Replay and archive

All eight trained checkpoints and saved predictions replayed exactly in separate processes. Every archive file was verified in Viper. Full parameter/feature gradients, magnitudes, per-channel AG sensitivities, profiles and initialization receipts are retained.

| Run | Purpose | Code revision | Viper snapshot |
|---|---|---|---|
|[36659796544](https://github.com/pvd232/rico-rebuild/actions/runs/36659796544)|One-seed screen|8194d52c8ba28b22f4cc16f0e10d2dd9ec55fc88|362d6307eb8737924ec4b224da9a56285deaab185b22204a831c5ff1d0411b1d|
|[36660238487](https://github.com/pvd232/rico-rebuild/actions/runs/36660238487)|Canonical seed confirmation|8194d52c8ba28b22f4cc16f0e10d2dd9ec55fc88|5121ab4b0cde1b09c19f1f21793a5de3fc037dddb27d419a650ee5e550230319|

Machine-readable summary: [analysis.json](../../../../archive/reports/direct_mil_gap/joint_hetero/analysis.json). Design: [PROTOCOL.md](PROTOCOL.md). Evaluated manifest: [evaluated_mil_joint_hetero_2026-09-30.json](../../../../archive/configs/evaluated_mil_joint_hetero_2026-09-30.json).
