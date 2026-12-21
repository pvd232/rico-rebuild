# RICO MIL residual recovery

[RTX missing-node diagnostics](rtx_fusion/README.md) · Graph messages improved average precision for 1,509 artificially hidden STRING profiles from 0.5515 to 0.7060. The seven genuinely missing evaluation queries showed mixed response changes.

[PPI in donor retrieval](RETRIEVAL.md) · Halving the retrieval weight raised mean HOLD from **0.622722** to **0.624197** across three rebuilt checkpoints. TUNE changed by **+0.000004**. The eight selected queries still averaged **252.7** effective donors.

[Dynamic graph and stronger process supervision](GAIN.md) · Raising the process weight to 0.30 raised the median sampled process-to-MIL gradient ratio to **65.36%**. HOLD reached **0.626170** against **0.626227** for masked reconstruction alone. Both stronger weights beat their matching shuffled means. The paired intervals include zero.

[Shared annotation encoder and fixed graph](SHARED.md) · Across nine fits, masked reconstruction with fixed similarities reached **0.625835** HOLD against **0.626227** with refreshed similarities. Real process supervision scored **0.625828** and shuffled supervision **0.625841**.

[Process membership and donor weights](PROCESS_PROBE.md) · Adding a bounded process similarity to the existing regulatory graph donors moved the frozen masked model from **0.626227** to **0.626358** on HOLD. The paired interval includes zero.

[Longer training and masked graph donors](WIDE.md) · At epoch 16, masked SVD256 reached **0.626227** on HOLD, Control64 **0.627295** and Response64 **0.629416**. The masked objective improved the learned graph across all three seeds.

[Removing supervised identity initialization](ANNOTATIONS.md) · Across 33 new fits, trainable annotation SVD256 scored **0.624379** on HOLD. At width 64, routing annotations through the graph alone in the student scored **0.620785** against **0.620727** with both paths.

[Matched graph and identity comparisons](FINAL.md) · At epoch nine, frozen Response64 scored **0.630340** on HOLD, trainable Response64 scored **0.630275** and frozen Control64 scored **0.626490**. Includes both two-step Hopfield fits.

[FIT support and ridge removals](MASK.md) · Masking unsupported features recovered **0.008557** HOLD Pearson Δ for the dynamic graph. The simpler ridge-free MIL model scored **0.629770**.

[Two-step annotation encoder](TWO_STEP.md) · The learned map selected on TUNE scored **0.630274** on HOLD against **0.630396** for the ridge reference. The variant removing the remaining ridge fits also changed graph learning and loss scaling.

[Graph and donor-reliability follow-up](GRAPH.md) · Estimating noise outside the decoder raised mean HOLD Pearson Δ to **0.630396** for Response64 and **0.627072** for Control64.

[Original four-model comparison](FOUR.md) · MIL Response64 reached **0.629966** mean HOLD Pearson Δ after joint training and donor reliability weighting. The sections below document the earlier inference-only experiment.

The experiment asks whether a single model can recover response signal outside its fixed 128-dimensional basis using its own donor weights. Family64 and Rank 8 are evaluated separately. Each number averages per-perturbation Pearson correlations over 5,000 genes, then over seeds 123464, 123465 and 123466. Each model uses 1,703 FIT donors. There are 82 TUNE and 272 HOLD perturbations.

## Main finding

Family64 with α = 0.75 led on TUNE (0.667048). On HOLD the mean rose from 0.626973 to 0.629724. The mean increase was 0.002751 across 272 perturbations, with a paired 95% interval of 0.002051 to 0.003569. All three seeds improved. The selected model improved 213 of 272 perturbations after averaging seeds. Uniform weights only raised the score to 0.627114. Removing the shared mean from the learned correction retained 95% of the gain. This result supports query-specific retrieval without establishing that the donors are causal biological neighbors.

This correction reuses the trained checkpoint and the FIT response bank. There is no ensemble, new neural parameter or retraining. The coefficient was selected on TUNE. The unit and replacement controls are shown for interpretation only.

## Selection

Each model chooses its own coefficient by the highest mean TUNE score with ties favoring the lower coefficient. The higher of these two TUNE means identifies the primary model. The controls and replacement diagnostic are excluded from selection. This is a direct exploratory replay outside VIPER. Earlier findings on these splits motivated the experiment.

| Model | Correction | TUNE | HOLD | HOLD by seed |
|---|---|---:|---:|---|
| Family64 | base | 0.664741 | 0.626973 | 0.626813, 0.627065, 0.627041 |
| Family64 | replacement | 0.666998 | 0.629792 | 0.629631, 0.629925, 0.629820 |
| Family64 | learned_0.25 | 0.665952 | 0.628341 | 0.628172, 0.628449, 0.628401 |
| Family64 | learned_0.5 | 0.666720 | 0.629257 | 0.629087, 0.629376, 0.629308 |
| Family64 | learned_0.75 (TUNE choice) | 0.667048 | 0.629724 | 0.629560, 0.629849, 0.629765 |
| Family64 | learned_1 | 0.666953 | 0.629755 | 0.629602, 0.629878, 0.629784 |
| Family64 | learned_1.25 | 0.666454 | 0.629367 | 0.629233, 0.629485, 0.629384 |
| Family64 | learned_1.5 | 0.665576 | 0.628588 | 0.628477, 0.628695, 0.628592 |
| Family64 | learned_2 | 0.662799 | 0.625971 | 0.625922, 0.626042, 0.625950 |
| Family64 | uniform_0.25 | 0.664783 | 0.627039 | 0.626878, 0.627133, 0.627106 |
| Family64 | uniform_0.5 | 0.664809 | 0.627086 | 0.626924, 0.627182, 0.627152 |
| Family64 | uniform_0.75 | 0.664820 | 0.627114 | 0.626951, 0.627211, 0.627179 |
| Family64 | uniform_1 | 0.664814 | 0.627122 | 0.626960, 0.627220, 0.627186 |
| Family64 | uniform_1.25 | 0.664793 | 0.627111 | 0.626950, 0.627209, 0.627175 |
| Family64 | uniform_1.5 | 0.664756 | 0.627081 | 0.626921, 0.627178, 0.627144 |
| Family64 | uniform_2 | 0.664635 | 0.626964 | 0.626808, 0.627057, 0.627026 |
| Family64 | centered_0.25 | 0.665911 | 0.628276 | 0.628108, 0.628382, 0.628337 |
| Family64 | centered_0.5 | 0.666655 | 0.629148 | 0.628979, 0.629264, 0.629202 |
| Family64 | centered_0.75 | 0.666977 | 0.629593 | 0.629429, 0.629713, 0.629637 |
| Family64 | centered_1 | 0.666891 | 0.629622 | 0.629469, 0.629742, 0.629656 |
| Family64 | centered_1.25 | 0.666416 | 0.629253 | 0.629116, 0.629368, 0.629276 |
| Family64 | centered_1.5 | 0.665576 | 0.628511 | 0.628395, 0.628616, 0.628521 |
| Family64 | centered_2 | 0.662908 | 0.626016 | 0.625956, 0.626090, 0.626002 |
| Rank 8 | base | 0.664324 | 0.621028 | 0.619954, 0.621603, 0.621527 |
| Rank 8 | replacement | 0.665779 | 0.622644 | 0.621561, 0.623158, 0.623215 |
| Rank 8 | learned_0.25 | 0.665534 | 0.622362 | 0.621282, 0.622933, 0.622872 |
| Rank 8 | learned_0.5 | 0.666151 | 0.623049 | 0.621966, 0.623606, 0.623574 |
| Rank 8 | learned_0.75 (TUNE choice) | 0.666188 | 0.623102 | 0.622019, 0.623638, 0.623650 |
| Rank 8 | learned_1 | 0.665671 | 0.622557 | 0.621474, 0.623063, 0.623133 |
| Rank 8 | learned_1.25 | 0.664634 | 0.621459 | 0.620374, 0.621933, 0.622072 |
| Rank 8 | learned_1.5 | 0.663120 | 0.619865 | 0.618772, 0.620304, 0.620519 |
| Rank 8 | learned_2 | 0.658844 | 0.615410 | 0.614284, 0.615780, 0.616165 |
| Rank 8 | uniform_0.25 | 0.664372 | 0.621092 | 0.620021, 0.621664, 0.621591 |
| Rank 8 | uniform_0.5 | 0.664402 | 0.621134 | 0.620066, 0.621703, 0.621633 |
| Rank 8 | uniform_0.75 | 0.664414 | 0.621153 | 0.620087, 0.621720, 0.621652 |
| Rank 8 | uniform_1 | 0.664409 | 0.621149 | 0.620086, 0.621713, 0.621648 |
| Rank 8 | uniform_1.25 | 0.664387 | 0.621122 | 0.620061, 0.621684, 0.621621 |
| Rank 8 | uniform_1.5 | 0.664347 | 0.621073 | 0.620014, 0.621632, 0.621572 |
| Rank 8 | uniform_2 | 0.664216 | 0.620908 | 0.619852, 0.621463, 0.621409 |
| Rank 8 | centered_0.25 | 0.665488 | 0.622301 | 0.621217, 0.622874, 0.622810 |
| Rank 8 | centered_0.5 | 0.666079 | 0.622953 | 0.621865, 0.623517, 0.623479 |
| Rank 8 | centered_0.75 | 0.666111 | 0.623001 | 0.621909, 0.623545, 0.623549 |
| Rank 8 | centered_1 | 0.665607 | 0.622476 | 0.621381, 0.622994, 0.623052 |
| Rank 8 | centered_1.25 | 0.664600 | 0.621422 | 0.620322, 0.621910, 0.622033 |
| Rank 8 | centered_1.5 | 0.663132 | 0.619891 | 0.618783, 0.620347, 0.620544 |
| Rank 8 | centered_2 | 0.658988 | 0.615617 | 0.614474, 0.616007, 0.616369 |

## Paired HOLD differences

The control uses the same coefficient as the corresponding selected model. Specific means learned minus uniform correction before scoring. Intervals use 10,000 paired bootstrap resamples of perturbations after averaging the differences over seeds. These intervals condition on the observed split and trained models. They omit selection and training uncertainty.

| Comparison | Change | 95% interval | Wins out of 272 |
|---|---:|---|---:|
| rank_selected minus rank_base | +0.002074 | [+0.001287, +0.002958] | 180 |
| rank_control minus rank_base | +0.000125 | [+0.000043, +0.000204] | 195 |
| rank_specific minus rank_base | +0.001973 | [+0.001203, +0.002849] | 181 |
| rank_learned_1 minus rank_base | +0.001529 | [+0.000538, +0.002620] | 165 |
| rank_replacement minus rank_base | +0.001616 | [+0.000617, +0.002710] | 170 |
| family_selected minus family_base | +0.002751 | [+0.002051, +0.003569] | 213 |
| family_control minus family_base | +0.000141 | [+0.000063, +0.000215] | 194 |
| family_specific minus family_base | +0.002620 | [+0.001926, +0.003414] | 201 |
| family_learned_1 minus family_base | +0.002782 | [+0.001932, +0.003746] | 192 |
| family_replacement minus family_base | +0.002819 | [+0.001974, +0.003787] | 198 |
| rank_selected minus rank_control | +0.001949 | [+0.001179, +0.002825] | 179 |
| family_selected minus family_control | +0.002611 | [+0.001919, +0.003406] | 200 |
| rank_selected minus family_base | -0.003871 | [-0.009517, +0.001332] | 153 |
| rank_selected minus family_selected | -0.006622 | [-0.012180, -0.001519] | 118 |

## Definition

Let Q be an orthonormal basis for the fixed decoder columns and Y the measured FIT responses relative to the global control. Project each FIT donor response outside that basis to form B = Y − (YQ)Qᵀ. W contains that model’s final retrieval weights, after temperature adjustment. The learned correction adds αWB to the original prediction. Uniform uses the same mean row of B for every query. Centered subtracts this shared mean from WB before scaling. Replacement removes the original prediction’s own component outside Q before adding WB at unit strength. The nonlinear decoder can already emit signal outside Q.

## Reproduction

Run python3 audit.py with NumPy to check the selection against receipts/lock.json, verify both parent models and the earlier Rank 8 unit correction against the previous scores, and regenerate summary.json, tune.csv and hold.csv. The files named by split and seed alone are prior reference scores. Each row of the CSV files corresponds to one perturbation and one seed.

The inference scripts require the original RICO prepared inputs and model checkpoints. Each model uses its corresponding input manifest. The first Rank 8 TUNE pass used trial/rank_replay.py. Its subsequent Family64 file check rejected a different input digest before scoring. The corrected trial/residual.py loads the original Family64 response file separately and retains the Rank 8 calculation. This archive omits cell data and weights.

## Run record

The inputs follow [the December RICO replay](../paper_replay_20261220/README.md) with three MIL seeds and original control programs. The source revision was [ac30ea89](https://github.com/pvd232/rico-rebuild/commit/ac30ea892c4b3db188b3168cf7c5bad07060e132). Each seed predicts independently. Averaging happens across evaluation scores. Each model makes its own prediction with one donor distribution.

The TUNE decision is in [lock.json](lock.json). [summary.json](summary.json) records the uncertainty estimates, seed results and file digests. [tune.csv](tune.csv) and [hold.csv](hold.csv) contain perturbation scores. The reproduction instructions above refer to the extracted run archive.

## Read the implementation

- [Residual inference, selection and audit](RESIDUAL_CODE.md) show how the model reuses its own donor distribution. The [residual archive](archives/RICO-MIL-residual-recovery.zip) reproduces these tables.
- [Previous donor study](DONOR_METHODS.md) covers the ensemble, direct retrieval, signed kernel and supervised donor comparisons. [Training and evaluation code](DONOR_CODE.md) and the [donor archive](archives/RICO-MIL-donor-study.zip) preserve the earlier experiments.
- To reproduce the statistics, extract each archive in its own directory and run `python3 audit.py` from there with NumPy installed. The archives contain scores and model digests. Rerunning GPU inference requires the separate original inputs and checkpoints.

## Next comparison — training with the residual

The 0.629724 result above used the original checkpoints. Joint training reached 0.629752 on HOLD. The paired interval includes zero. See [the three-seed comparison](JOINT.md).

[off_basis.py](trial/off_basis.py) forms a fixed bank of measured FIT responses outside the 128-column basis. The extra prediction is a weighted sum of those rows using the model’s own masked retrieval weights. Only the response bank is detached. Gradients through the weights can change which perturbations the model retrieves.

- **Selection** uses residual recovery at 0.75 for TUNE checkpoint selection and inference. The training objective is unchanged.
- **Joint** uses the same correction during training as well. The gene-space loss sees the corrected predictions. The remaining losses stay unchanged.

Both arms start with the same saved 25-epoch teacher for each seed and continue the original teacher updates. The [builder](trial/build.py) edits an isolated copy of the library. The [driver](train.py) records the source hashes, seed, configuration and teacher digest. Use the original prepared workspace in an environment with the RICO dependencies and CUDA. These commands run from the repository root.

```sh
python -m experiments.mil_residual_20261221.check
python -m experiments.mil_residual_20261221.train "$WORKSPACE" "$OUT/selection_123464" selection 123464
python -m experiments.mil_residual_20261221.train "$WORKSPACE" "$OUT/joint_123464" joint 123464
```

Repeat for 123465 and 123466. Freeze both arms’ selected checkpoints and their mean TUNE ordering before loading any HOLD targets. Compare each result with the 0.75 inference correction at the original checkpoint. This separates the effect of checkpoint selection from the effect of training through the residual.

[Paired residual training results](JOINT.md)

[Follow-up donor study](FOLLOWUP.md) · Ten new inference settings tested on both identities. The primary MIL rule remained unchanged.
