# TxPert and AdaPert split definitions and KL-only replay

## Scope and result

The exact released TxPert K562 membership was recovered and replayed with a freshly
trained RICO asymmetric KL-only Hopfield. Canonical test Pearson Delta is
**0.5717894190**; the three-seed mean is **0.5800991132**. All six selected
validation/test prediction matrices replay exactly in a fresh process.

This is a split/cohort replay on RICO's canonical CP10K assay, not a reproduction
of the native CP4000 cell preprocessing or a numerical comparison to paper tables.
An independently certified AdaPert author membership was not recovered. Its table
counts match the released TxPert data exactly, but counts do not identify genes.
There are not two independently authenticated split replays here.

## Three source definitions that must remain separate

| Source | Training | Validation | Test | What is established |
|---|---:|---:|---:|---|
| Attached TxPert v1, section 4.2.1 | target 56.25% | target 18.75% | target 25% | Perturbation-disjoint; validation PD selects hyperparameters |
| Actual released TxPert K562 manifest | 733 treated genes plus ctrl | 82 treated genes | 272 treated genes | Exact ordered lists, verified original pickle |
| Attached AdaPert v1, Table 4 | 734 entries / 111,770 cells | 82 / 10,918 | 272 / 38,475 | Counts, not independently recovered author gene lists |

The released treated-gene fractions are approximately 67.43% / 7.54% / 25.02%.
TxPert's later onboarding helper `define_splits_singles` has defaults 65% / 10% /
25%, random_state=42. That helper is not substituted for the released manifest.
No paper-ratio random split was fabricated or mislabeled as the authors' original.

Both supplied papers reserve whole perturbations, not randomly selected cells of
seen perturbations, for validation and test. TxPert explicitly selects hyperparameters on
validation Pearson Delta; AdaPert Appendix E states this for baseline tuning.
Cross-cell-line and double-perturbation tasks have other contracts; this report addresses K562 unseen single perturbations only.

## Release identity and control arithmetic

Official repository: `valence-labs/TxPert`, source `08d82eea86746b044cf7531f4ec8c5f60e1cb73f`.
Data: Zenodo record 15420279, `K562_single_cell_line.zip`.
Original membership: `cache/K562_single_cell_line/splits/train_test_split.pkl`.
SHA256: `d05a0fe13bf24a4892a54ed8840d67c0a8322456e8a7ba50625b3ab0dd6f464c`.
The committed ordered JSON is `provenance/response_objective/validation82/native_splits.json`,
SHA256 `6490a6658cbd407c28bf7a781904a21f5b3ebf5a41b7a44e0621ce4441e7224b`.
All three lists were compared to the original pickle, including order, and matched.

The released H5AD has 161,662 cells, 5,000 outputs and 48 batches. Its train
membership includes 10,691 shared control cells plus 101,079 treated cells.
The 734 train entries therefore mean 733 treated perturbations plus `ctrl`.
AdaPert Table 5 sums to 733 treated training perturbations and 101,079 cells,
matching this control arithmetic. Val/test cell counts also match Table 4 exactly.
This is strong source compatibility evidence, not a cryptographic AdaPert-ID proof.

Five conditions exist in the H5AD but not in any released split: RPS10-NUDT3
(164 cells), C14orf178 (143), C7orf26 (84), SEM1 (78), FAU (30). These total 499.
Read-only inspection found all five target names absent from the released
`data/gears_gene_set.csv` vocabulary; the official datamodule filters conditions
whose tokens are outside that vocabulary. No missing condition was silently
assigned to training or appended to evaluation in our replay.

## How membership differs from our original split

| Original role | Released TRAIN | Released VAL | Released TEST | Excluded |
|---|---:|---:|---:|---:|
| FIT, 1,427 | 456 | 45 | 155 | 771 |
| TUNE, 357 | 108 | 15 | 38 | 196 |
| HOLD, 273 | 169 | 22 | 79 | 3 |

The released universe has 1,087 treated perturbations, not all 2,057 RICO targets.
970 original targets are outside it. This is not merely reducing validation to
82 and moving the other 275 into training: released training has only 733 donors.
193 of the new 272 test targets were old FIT/TUNE. Old trained weights and old
supervised feature transforms cannot be evaluated on them as unseen predictions.
The current user instruction authorizes a separate benchmark and these role changes.

Response strength below is the L2 norm of canonical global deltas, not DEG counts.
Thresholds [2.3925098780, 3.2640329275, 4.7562792221] come from original FIT only.

| Group | Median response norm | Weakest quartile | Stronger half |
|---|---:|---:|---:|
| Original TUNE | 3.203288 | 85/357, 23.8% | 170/357, 47.6% |
| Original HOLD | 4.415909 | 18/273, 6.6% | 205/273, 75.1% |
| Released TRAIN | 4.546603 | 39/733, 5.3% | 577/733, 78.7% |
| Released VAL | 4.529466 | 7/82, 8.5% | 62/82, 75.6% |
| Released TEST | 4.227181 | 15/272, 5.5% | 204/272, 75.0% |

The released validation/test mixture is more similar on this descriptor, while
both differ from the original TUNE population. That does not prove equivalence
in biological functions, donor coverage, or all determinants of prediction error.

## What was retrained

The default research model is the standalone asymmetric Hopfield with fixed,
newly fitted grouped-ridge Family64 and observed-effect SVD64 donor keys.
It is not Direct-MIL, a learned graph encoder, or the historical control-key freeze.
The KL teacher uses correlations of decoder-reconstructed response profiles.
Training probabilities use temperature .041 and exclude self donors.
No MSE or radial-routing intervention enters the optimized loss.

The released TRAIN alone fits the response decoder, effect-key and Family64-target
SVDs, raw-prior and identity moments, Family64 ridge, control-state cluster bank,
control-imputation MLP and shift regression. VAL selects the control MLP checkpoint,
shift penalty and Hopfield checkpoint/retrieval policy. Test never chooses them.
The controls-only program bank and corrected external priors are unchanged.
Step-1500 state projection and OT matching were rebuilt for the new TRAIN+VAL.
The coefficient projector is linear and applied to per-perturbation means; this
is algebraically the mean cellwise projection, without a bitwise-rounding claim.

Three seeds (123457/123458/123459) received 180 updates of the existing encoder,
optimizer and policy grid. The validation-selected epochs were 180/40/40.
The first seed selects the budget endpoint; convergence is not claimed.
Old HOLD responses are now permitted in new TRAIN where the manifest assigns them.
This remains developmental benchmarking, not an untouched external confirmation.

## Scores on the canonical RICO assay

| KL-only experiment | Validation mean PD | Canonical test PD | Three-seed mean test PD |
|---|---:|---:|---:|
| Original 1427/357/273 split | 0.341997786 | 0.570767845 | 0.570064394 |
| Released 733/82/272 membership | 0.633767286 | 0.571789419 | 0.580099113 |

Released test PD by seed: 0.571789419, 0.583987027, 0.584520894.
The difference between full-test means is +0.010034719, but the test populations
are different and the entire supervised training set has changed.

On the 79 targets held out by BOTH protocols, using identical canonical targets:

| Seed | Original-model PD | Released-split-model PD | Difference |
|---|---:|---:|---:|
| 123457 | 0.571035529 | 0.558221038 | -0.012814491 |
| 123458 | 0.576068730 | 0.563938606 | -0.012130124 |
| 123459 | 0.567464233 | 0.570173106 | +0.002708873 |
| Mean | 0.571522830 | 0.564110916 | -0.007411914 |

Thus the higher full-test average is not evidence of a uniform improvement.
The common cohort is smaller and not selected to be representative, but it avoids
confusing different test identities with a paired improvement on the same targets.

The macro training-mean global-delta baseline scores TUNE/TEST 0.214486/0.358325
on the original split, versus 0.374274/0.355305 on the released split. Validation
becomes easier even for this nonlearned predictor; it is not solely neural learning.
These are fixed descriptive baselines, not alternate selected models.

## Why these are not native paper-table scores

The primary replay intentionally retains RICO's CP10K-normalized canonical cells,
its 5,000-gene axis, OT matched-effect target construction and global-control PD.
For the released TRAIN/VAL/TEST identities, RICO contains 117,183 / 12,953 / 44,958
treated cells (plus 10,576 controls), different from the native archive counts.
The official TxPert README documents strong-signal filtering, CP4000, log1p and
5,000 HVGs; its paper uses batch-matched controls for delta evaluation.
AdaPert v1 names cell-eval and defines deltas against control, without supplying
an independently authenticated preprocessing/split executable in the inspected sources.
The current result must not be advertised as beating TxPert or AdaPert's published
numbers. Importing their split identities does not import their entire assay.

## Completion and provenance

Training run 36274213230, source 768d6e451e4defcacbfd67ffecd8a7dee4e1a016,
completed all fits. A reference-schema reporting exception was repaired afterward.
Completion/report run 36275498541 at 55c12ece1657f4d0c6f6624684627a25309bde43
reused those exact saved artifacts; no second training run was required.
Six prediction matrices replayed bitwise. The original training gate passed 21
focused tests; completion adds the reference-schema and common-ID join tests.

Verified Viper snapshots:
- Replay, 63 files: `30adf28ce70bf54d2b58cd4e414fe4e0f4a7544f6f036a1392fd6e78715a9666`.
- Membership/common-test analysis, 5 files: `ee2d9a3c359cedf158703af9ee06d79883b7a2ecef22e0d779d85ddd7dbfe0e8`.

Compact receipts are in `provenance/response_objective/paper_splits/`.
All 2,057 original target memberships, including explicit exclusions, are in
`comparison/perturbation_memberships.csv`. Column values fit/tune/hold map to
train/validation/test. The native ordered condition lists remain in
`provenance/response_objective/validation82/native_splits.json`.
The code entrypoints are `paper_split_inputs`, `paper_split_replay`,
`paper_split_audit` and `paper_split_report` under `rico.research.response_objective`.

## Source boundary and unresolved AdaPert membership

The attached sources are AdaPert arXiv:2602.18885v1 (Table 4/5, Appendix A.1)
and TxPert arXiv:2505.14919v1 (sections 4.2.1–4.2.2). Their PDF hashes are recorded
in `source_contract.json`. The later AdaPert v2 is a separately inspected source,
not a replacement for the attached version's DEG-category definitions.
Official author-lab publication entries and inspected arXiv/PDF resources did not
provide an independent AdaPert split file. A guessed seed, matching proportions,
or matching counts cannot certify the exact author memberships. Therefore the
AdaPert-specific replay is unverified, rather than being presented as a second
completed author-split experiment. No code or data access blocker remains.
