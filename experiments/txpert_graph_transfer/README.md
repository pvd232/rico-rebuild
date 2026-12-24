# TxPert graph-transfer comparison (non-commercial research only)

This independent experiment evaluates the released public GAT checkpoint from
[TxPert](https://github.com/valence-labs/TxPert/tree/08d82eea86746b044cf7531f4ec8c5f60e1cb73f)
on the publisher's original K562 data and split from
[Zenodo 15420279](https://zenodo.org/records/15420279). The released model and
code remain subject to Recursion's non-commercial license; neither is included
in this repository or uploaded to public storage.

The exact GAT axis is 9,853 gene nodes plus the control sentinel, and the
released graph is STRING v11.5 top-20 incoming edges. The graph-only arm
replaces only the subgraph induced by exact unique HGNC-mapped RICO genes.
Outside-induced edges remain unchanged, and only nodes with zero incoming
coverage after substitution receive their original incoming edges back.
RICO's exact active seven gene relation channels (signed/unsigned computational
directions and DepMap) are collapsed to directed unweighted gene-gene pairs.
PPI-message and gene-region edges are excluded: this is a homogeneous
projection, not the heterogeneous RICO encoder. None of the coordinates or
edges are learned from response labels.

Projection inputs: the native published-FIT source manifest
`01MAM3EHP31QKVKZVRFNC6900K` and exact raw prior source digests listed in
`rico.experiments.txpert_projection.SOURCE_SHA`. The exact projection
SHA-256 is `275095c3e97cf77faf8436240c116b9038575bcbae5f49318bcd3ffca6c5337f`.
2,042 of 2,057 RICO catalog genes uniquely align; all 733 FIT, 82 TUNE and
272 HOLD perturbations align. The projected edges do not use RICO outcomes.
The publisher weights, basal model, decoder, control strategy and evaluation
remain identical. Both graphs are frozen before any score is seen.

The external evaluator uses the publisher's original data loader, evaluator and
batch-matched Pearson-delta metric. It verifies real-batch prediction parity
before caching the control-independent GAT embeddings for evaluation. The
independent native stage verifies the exact profile files and recomputes
Pearson delta. A second local native stage verifies the compact receipt and
per-perturbation membership/means without transferring the profile matrices.
Only compact evidence is retained; no third-party checkpoint or cell data is
transferred back to the Mac. No public publication.


## Results (publisher Pearson delta; seed 1)

| Graph | Frozen TUNE | Frozen HOLD | Fine-tuned TUNE | Fine-tuned HOLD |
|---|---:|---:|---:|---:|
| Released STRING GAT | .599593 | .595494 | .605362 | .595491 |
| RICO gene projection | .548975 | .528257 | .604160 | .563971 |

The frozen comparison shares exact checkpoint digest
`f533fb0771b9b7eaa1989cc9a6d056d0c4a69700b33c3573ad84b6bc7268fabb`
and weights digest
`5aeb9ccc9a33fe46ddf0d7f99669bed8ffe6dae675f14332634d32f18ea5f06b`.
Graph edges change from 189,345 to 230,810 occurrences; 166,124 edges outside
the mapped block are retained, 17,357 removed, 58,822 added; original incoming
edges are restored to 10 otherwise isolated nodes. TUNE matches 82 perturbations
(10,918 cells), HOLD 272 (38,475 cells). All evaluation genes are mapped.

Fine-tuning uses only the graph encoder (including learned node embeddings);
basal and decoder weights are frozen and dropout disabled. Both start from the
same published checkpoint and receive the same AdamW, seed, full-FIT weighted
MSE objective, TUNE checkpoints every 10 steps, minimum 30, patience 3, cap 100.
MSE is compressed by exact matched-control batch and perturbation groups with
cell-count weights; within-group target variance is constant in the gradient.
733 FIT perturbations: 101,079 perturbed cells, 10,691 controls, 30,008 groups.
STRING selects step 10/40, projection step 60/90. HOLD is instantiated only
after both selections freeze. This is matched fine-tuning, not a full
publisher retrain or direct transfer of the entire heterogeneous encoder.
The projection largely closes the TUNE gap after adaptation, but remains
.03152 behind on HOLD. No claim of statistically established superiority or
general equivalence follows from a single paired seed.

Remote independent native check-ins:
- Frozen `01MAMGEH0TXDG1V9A19206P9TZ`
- Fine-tuned `01MAMGVXAHK4Q2BHGXDPC14CWD`

Local compact-only native receipts:
- Frozen `01MAMGS4E9T1T80SXZTXVV5Z7Q`
- Fine-tuned `01MAMGXFJS6VSY4JP0ZNY3PFAD`

Exact scores, per-perturbation metrics, executed source identity and compact
receipts are under `evidence/direct` and `evidence/finetune`. The remote
native checker independently recomputed Pearson on matched-control group
mean profiles; local check-in recomputes mean from per-perturbation scores
and verifies exact compact receipt bytes. Full remote profiles/checkpoints
are not available from the retained compact receipts. No licensed third-party
checkpoint or cell data transferred to Mac; no public upload or push.

## Learned representation transfer (matched adapters)

The edge-only graph replacement above discards the learned heterogeneous graph
semantics. This separate experiment extracts the 128-dimensional normalized
query vector from the actual selected RICO P7 G model trained on the publisher's
exact 733 FIT perturbations. Source training run
`01MAM3XKBMD35ZYGKJWY4FB79T`, preparation
`01MAM3EHP31QKVKZVRFNC6900K`, independent score
`01MAM49X1F65451261HVQK985R`, seed 123465, selected epoch 11. The checkpoint
and exact response bank digests are recorded in the extraction audit. Graph-on
and graph-off share the same learned student, prior features and weights;
graph-off removes only the graph-input injection. The graph observation row
map and response donor keys are verified to contain exactly 733 FIT observations;
TUNE/HOLD truth is not passed to extraction. 970 extra context-only prior
identities contribute no extra observed response. Only the 1,087 uniquely
HGNC-aligned evaluation/training query representations are exported.

Three matched affine adapters (128→64, 8,256 trainable parameters) feed the
unchanged published TxPert GAT basal state and decoder. The matched publisher
control is FIT-only PCA128 of its frozen hidden pre-output state. RICO uses its
actual graph-on and graph-off queries; all arms standardize on the same 733
FIT rows and initialize by FIT-only ridge alignment to the released 64D
perturbation vectors (ridge .001). All publisher weights, control embedding and
other nodes remain frozen. Optimization uses identical AdamW .001, zero weight
decay, grouped full-FIT MSE and official TUNE selection, then publisher HOLD
replay only after all arms have frozen. The unadapted released model is
re-evaluated as an exact baseline.

| Frozen representation | TUNE (100) | HOLD (100) | TUNE (500) | HOLD (500) |
|---|---:|---:|---:|---:|
| Unadapted released GAT | .599593 | .595494 | .599593 | .595494 |
| TxPert hidden + adapter | .603139 | .591123 | .605123 | .593242 |
| RICO graph-off + adapter | .619688 | .578867 | .627894 | .586139 |
| RICO graph-on + adapter | .632251 | .582385 | .640355 | .591882 |

All three adapter arms selected update 100/100 with TUNE still increasing.
This TUNE-only observation justified the predeclared extended matched limit
500, min100/patience5 at 10-update validation intervals. The exact prior
TUNE-only histories (no HOLD values) are hash-bound and each arm reproduces
all 0–100 values within 2e-6 before continuing. All three selected update
500/500; this is budget-limited, not claimed convergence. At 500, actual
learned graph injection improves TUNE by .012461 and HOLD by .005743 relative
to its own graph-off counterpart (146/272 HOLD perturbations improved).
Paired descriptive perturbation bootstrap 95% HOLD interval
[-.003433,+.015465] includes zero. Graph-on remains .003612 below the
unadapted released model on HOLD, and .001360 below the matched TxPert
hidden adapter. This is evidence of potentially useful graph contribution
under matched adapters, not demonstrated superiority or a full TxPert
heterogeneous encoder swap.

Native representation extraction: `01MAMJ8PW1Q0NQ2P657NEQ6DV8`;
local reusable representation artifact: `01MAMJH1SBZ8SSPX3RXW89HJ3F`.
Compact user-owned query features digest:
`22f4fd3c7400b5ed0c4a951b4e8896a10ec3199ca1a5d3291e2487ebba5d486b`.
No model weights or evaluation outcomes are included.

Remote independent native verification: 100-update `01MAMJWK0CEQ8MC8S742DMCXFB`,
500-update `01MAMMKY2VX2Q2NJK3CA8B53F6`.
Local compact native receipts: 100-update `01MAMK4S1WTPDGPBG7829MM2C7`,
500-update `01MAMMNY3QR2S6JN3JAAG0Q2BC`.
Evidence directories `evidence/representation`, `evidence/adapter100`, and
`evidence/adapter500` contain hash-verified provenance and scores; descriptive
paired resampling in `evidence/adapter_comparison.json`. The native remote
checker independently verifies the publisher's matched-control group profile
Pearsons. Mac retains only compact score/receipt records and the user-owned
FIT-learned unlabeled query representation artifact; no third-party weights,
checkpoints, cell data, or evaluation target arrays were transferred.
