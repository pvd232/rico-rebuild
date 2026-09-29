# Locked Direct-MIL architecture — agent handoff (2026-09-28)

The user has approved this configuration and ended experimentation. Preserve it; do not silently substitute another teacher branch, change evaluation populations, reopen the control predictor, or start more sweeps. All numerical experiments were run in GitHub Actions on the NVIDIA L4, not locally.

## Authoritative receipt and results

Repository: `pvd232/rico-rebuild`. Branch: `experiment/direct-mil-identity-20260927`.

- [Frozen receipt at the numerical freeze](https://github.com/pvd232/rico-rebuild/blob/3a76c0e9cba9b0e8133a38dac7e8d8a67d9db1ae/configs/frozen_direct_mil_intact_interactions_go_candidate_2026-09-28.json)
- [All 42 evaluations, paired seeds, and provenance](https://github.com/pvd232/rico-rebuild/blob/3a76c0e9cba9b0e8133a38dac7e8d8a67d9db1ae/reports/direct_mil_gap/intact_interactions/RESULTS.md)
- Selected recipe: `split_go_learned_e16`; canonical student seed `123460`; teacher epoch25; student epoch16.
- Executed training source: `cd6dc4db428bdd43220059775a0e0691112524ff`.
- Actions: [36387342869](https://github.com/pvd232/rico-rebuild/actions/runs/36387342869).
- Viper snapshot: `74918d786f42d8ebd4449af444209924d1e51614684fc1e7e34eb531685cb21f`, GCS bucket `mantra-mlfg-prod-uscentral1-8e7a`, prefix `viper`, owner `pvd232`, workspace `rico_rebuild`.
- Artifact prefix: `experiments/direct_mil_press_graph/36387342869/`.
- All213 cloud files (1,156,521,594 bytes) verified; fresh-process identity, teacher-key and prediction replay max absolute error0.0. Canonical base/GO repeat prediction hashes also matched exactly across runs.

| Student seed | TUNE Pearson delta | HOLD Pearson delta |
|---|---:|---:|
|123460|0.367272210438|0.590928870141|
|123461|0.366929287653|0.590948588446|
|123462|0.364134936855|0.588098608267|
|Mean|0.366112144982|0.589992022285|

The mean is approximately0.59 but strictly below0.590000 by0.000007978. These are three student seeds sharing one fitted teacher, not three independently trained teacher/student pipelines. No prediction ensemble is deployed. HOLD-guided development selection was explicitly authorized; HOLD is not an independent final test. All parameter fitting remains FIT-only, with no FIT+TUNE refit.

## 1. Shared biological identity: what changed

One176-D identity is supplied to the student, teacher biological-conditioning tower, and learned donor-similarity head:

`[non-interaction supervised64, intact interaction112 / FIT_RMS]`.

The first branch uses only gene-family annotations (8810-D materialized source), CORUM (128-D materialized source), and independent GO annotations (FIT-only PCA256 plus an availability indicator). GO features are row-L2-normalized before concatenating their indicator. FIT-standardized grouped ridge predicts64 centered/whitened response coordinates derived from the rebuilt FIT response coefficients; source penalties1, ridge scale100000. The saved producer applies the same FIT-fitted transforms to TUNE/HOLD. This is response-supervised biological geometry, not unsupervised PCA of concatenated priors.

The second branch is the intact FIT-only PCA112 interaction-union embedding. Its sources are BioGRID, IntAct, HuRI, APID, Complex Portal and ComPPI interaction evidence, provider presence/degree and ComPPI compartment features. It is not STRING-only or pure adjacency-only. Divide all112 coordinates by one scalar RMS calculated over FIT entries. **Do not residualize it against supervised64.** No interaction block enters the first branch; no second spectral-PPI or PPI/Joung composite is present.

These inputs are hash-pinned materialized modern primitives with source receipts. They were not freshly downloaded in the final sweep and are not arbitrary unverified embeddings. Biological overlap, such as CORUM versus Complex Portal or GO versus gene families, remains; source-path deduplication does not establish independent biological information. Localization was not added separately because compartment information already enters the interaction union.

GO improved TUNE and HOLD in all three paired seeds, adding mean HOLD+0.001251978 over the same clean split without GO. ESM was flat, Pfam harmed canonical HOLD, Reactome gave only a small canonical gain, and removing CORUM slightly hurt. Those additions are not active. No AlphaGenome, mixed shared biological embedding, Joung diffusion, heterogeneous graph encoder or old-predictor distillation is active.

## 2. Cell populations and evaluation truth

The adopted response/evaluation contract is **historical treated cells / current controls**, not the original current-QC truth and not the fully historical truth.

| Population | Historical pinned atlas | Additional current-QC selection |
|---|---:|---:|
|All atlas cells|310385|302166|
|HOLD treated cells|46194|44659|
|Global controls|10691|10576|
|FIT treated cells|202537|197151|

The historical atlas already had `qc_pass_minimal`; all cells in that pinned atlas passed it. Do not describe310385 as unfiltered raw experimental cells or assert that no QC ever occurred. Additional current QC removed8219 atlas cells, including1535 HOLD treated cells and115 controls. We restored treated-cell populations for the response task but retained the current10576-control reference.

Evaluation truth is the perturbation mean minus the global control mean, on the fixed5000-gene panel, in per-cell log1p-CP10K space. Splits remain1427 FIT /357 TUNE /273 HOLD perturbations. Changing either population changes truth. The original0.574751 and historical0.602550 scores used different truth contracts; do not subtract them from this candidate as a same-truth performance gain. Fixed historical predictions rescore to0.608486435 under the adopted mixed-population truth; that is a reference, not a promised reachable model target.

**Retained exception:** the teacher's privileged cell bags still use the original197151 FIT treated cells. Its newer biological conditioning is unified, but its cell population/projection/targets were intentionally retained from the original modern teacher contract. The response donor/output path uses restored202537 FIT treated cells. This difference was explicitly explained and accepted by the user after freezing.

## 3. Response210 basis, targets and donor values

The output response geometry was rebuilt from restored FIT treated means with the existing matched-control means held fixed. Preserve the deterministic FIT-only signed-SVD/ridge producer: rank210, signed-SVD threshold0.15, decoder ridge0.001, and centered coordinate-projection ridge0.001. It is not a replacement PCA or a nonnegative-coordinate solver. The paired rebuilt decoder and coefficients must travel together.

The active student targets and donor values are `response_targets.npz['rebuilt_fit']`; decoder is the rebuilt5000-by210 matrix. The Family/non-interaction64 response-supervision frame is also rebuilt from these FIT coefficients using its centered/whitened direct-SVD64 target recipe. The student is retrained; an earlier frozen-student diagnostic is not the deployed configuration.

Memory is all1427 raw rebuilt donor coefficient rows. No newly added ridge-whitening/teacher-neighbor smoothing or top-L truncation is used in this selected recipe.

## 4. Teacher: distinguish64-D cell inputs from210-D supervision

**The final receipt does NOT use the earlier raw210 cell-input teacher.** That was a separate tested/pinned branch (`frozen_direct_mil_teacher_raw210_candidate_2026-09-27.json`). Its sampled-FIT, padding-inclusive normalization did not carry into this final model. Do not merge that branch by verbal description.

Active teacher inputs are:

- Shared176 biological identity for the FIT perturbation.
- Up to192 deterministically evenly selected FIT residual cells, each represented by64 projected response coordinates, plus a padding mask.

Let `C_old` be the original modern FIT perturbation-level210 coefficients and `D_old` its gene decoder. The archived response64 builder takes the top64 right singular vectors `V64` of **uncentered** `C_old`. It constructs `E_old = D_old (D_old^T D_old + 0.001 I)^(-1)`. Each matched-response cell residual `r` is projected as `r E_old V64`. Per-coordinate mean and standard deviation are computed from the1427 perturbation rows `C_old V64` (std floor1e-6), then applied to sampled cells. These are perturbation-level FIT moments, not flattened sampled-cell moments. Padding is zero-filled and masked in attention. The final run reuses the verified `old_bags` and masks from archived teacher inputs.

The cell encoder is64→256→128 with SiLU and LayerNorm. The biological query tower is176→256→128. Add the identity query to cell encodings, apply four-head128-D cell self-attention with residual LayerNorm, then masked learned attention pooling. The pooled vector is L2-normalized to produce the128-D donor key. A separate coefficient head reads the **unnormalized pooled vector** and predicts210 standardized coefficients.

Thus210-D coefficients are teacher **supervision and reconstruction/retrieval values**, not its direct per-cell neural input in this frozen model. Teacher coefficient targets are the original `current_fit`, with FIT per-coordinate mean and std (floor1e-6); use `(C_old-mean)/std`. Decode head outputs by undoing this standardization and applying `decoder_current`. The teacher gene target is `matched_current_fit`. These are intentionally distinct from the rebuilt student/donor/output targets.

Teacher loss is coefficient z-score MSE + matched-response gene-space MSE + retrieved-coefficient z-score MSE +0.2×(1−coefficient row correlation). Each epoch refreshes a detached FIT donor-key bank; queries receive gradients while the lagged donor bank does not. Teacher retrieval temperature0.10, self donor excluded. The freshly retrained teacher is kept at epoch25; its FIT keys are then frozen for student training. Teacher response truth is FIT-only; no observed TUNE/HOLD-response teacher embedding is used.

## 5. Control state and gene shift are separate stages

Retain the existing cluster control-state predictor. It predicts probabilities over64 control-state clusters; multiplying by the saved cluster decoder yields the deployed control-state descriptor. The artifact called `ctrl19` actually contains20 columns in this stack. Its underlying control programs, cell-state projection, original biological input branch, cluster predictor and deployment outputs were not rebuilt during MIL identity changes. Therefore the phrase “shared biological identity” applies to MIL consumers, not to a replacement of the entire control predictor's upstream prior stack.

A separate FIT-only ridge translates control state into the gene-space difference between the matched-control reference and the global-control reference. It is not another predictor of the control state. Fit it from observed FIT control descriptors and saved FIT gene-shift targets; apply it to cluster-predicted descriptors at deployment. TUNE and HOLD take the same predicted-control route. The adopted penalty was retuned from1000 to10000 using TUNE; no FIT+TUNE refit. Direct control-state ridge was tested but explicitly rejected for adoption in favor of retaining the cluster predictor.

Final prediction is `retrieved_coefficients @ rebuilt_decoder.T + predicted_gene_shift`. Keep this addition; coefficient decoding alone gives a matched-control residual, not the required global-control delta. Do not add a second control correction.

## 6. Student, similarity and inference

One Direct-MIL student:176→256→256→128, normalized128-D query. No multi-prototype routing. Fresh deterministic random initialization; the interaction first-layer columns are inversely rescaled to preserve the random function under scalar input normalization. No old trained student outputs or weights are used as fitting targets.

The similarity head is a jointly learned `Linear(176,64,bias=False)`, initialized `[I64,0]`, followed by cosine similarity. Anchor penalty is `0.1 * ||W-W_initial||_F^2 /64`. The interaction coordinates are available to the learned head; it is not permanently restricted to the first64.

Student loss: coefficient MSE +0.2×(1−coefficient correlation) + teacher-alignment cosine loss with weight1, plus the similarity anchor. AdamW lr0.001, weight decay0.0001, batch128, gradient clip5. Keep epoch16. The special0.25 residual-column update multiplier from the superseded residualized candidate is not active.

Both student training and inference score donor j as `cos(student_query_i, teacher_key_j)/0.20 + 4*cos(metric(identity_i), metric(identity_j))`. Softmax over all1427 FIT donors gives weights for a convex combination of their210-D coefficient values. Mask self donors for FIT training/diagnostics. Do not accidentally inherit module-level historical defaultsT0.10/family12; the executed harness suppliesT0.20/family4. Teacher-training retrieval uses its separateT0.10 objective as described above.

There is no added Step03 calibration, no16-route readout, no slope correction, and no prediction ensemble. Step02 and Step03 HOLD are equal. Every head uses the same saved biological identity, but different learned projections are intentional.

## 7. Replay and implementation map

Under the final Viper artifact prefix:

- `identities/split_go_learned/identity.npz`: `identity_fit/tune/hold` and perturbation axes.
- `identities/split_go_learned/metadata.json`: FIT scaling, ridge configuration and source/array hashes.
- `teachers/split_go_learned/teacher.pt` and `keys.npz`: retrained teacher and its frozen FIT keys.
- `arms/split_go_learned_e16_s123460/model.pt`: canonical complete student and metric state.
- `arms/split_go_learned_e16_s123460/hold.npz`: canonical prediction.
- `parent/fixed/response_targets.npz` (`rebuilt_fit`), `parent/fixed/decoder.npz`, `parent/fixed/shifts.npz`: fixed inference values and readout.

Canonical checkpoint SHA256: `02c208eec6758607748e65ccbf7b9635bfa064503c7d7fa5b17bb77fa3480e39`.
Canonical HOLD prediction SHA256: `d7e4a1fbd284a7adc3a83e357ed69779bde9c8298d5f7242ec962228edeea9ba`.

Code: `src/rico/experiments/direct_mil_split_prior_probe.py` orchestrates the selected experiment; `direct_mil_ppi_dedup.py::train_teacher` binds the actual old response bags and targets; `direct_mil_teacher_closure.py::build` defines that archived response projection and normalization; `clean_mil_frozen_teacher.py::PrivilegedTeacher` defines the teacher; `direct_mil_1500_clean_recovery.py::teacher_bank` defines its loss. `src/rico/domain/single_ppi_direct_mil.py` exposes explicit-input student inference, while the selected run's verified replay used the experiment harness. Do not claim a new standalone serving replay for this candidate without performing one.

The saved bundle covers the pinned2057 perturbation catalog, not an already validated feature service for arbitrary new genes. Prior receipts remain preserved. No numerical work is requested by this handoff.
