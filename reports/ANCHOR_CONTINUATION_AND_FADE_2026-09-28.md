# Frozen-teacher continuation and fading response anchor

**Result:** longer student training and a fading teacher anchor each produced a modest improvement. The best fixed fading-anchor endpoint is HOLD 0.5791906668478631, still 0.0008093331521369 below 0.58. The frozen go-forward and best unanchored fresh-response receipt are unchanged.

The constant-anchor continuation increased six-run mean HOLD from 0.578143 to 0.578418 and worst-case HOLD from 0.577529 to 0.578084. Mean TUNE decreased from 0.349150 to 0.349029. Mean HOLD was approximately flat between epochs 28 and 32; this does not support assuming that indefinite continuation will close the remaining gap.

On the matched four-run fading comparison at student 32, mean HOLD increased from 0.578525 to 0.578697 and best HOLD from 0.579132 to 0.579191. Mean TUNE decreased slightly from 0.349018 to 0.348985. Three of four matched HOLD pairings improved. Fading is a modestly better compromise in this screen, not a demonstrated seed-robust route to 0.58.

Fading restored teacher FIT retrieval correlation from 0.721537 to 0.736194 and reduced direct standardized coefficient MSE from 0.683325 to 0.668462. It retained substantial coordinate agreement, but teacher-seed HOLD gaps at student 32 increased from 0.000247/0.000579 to 0.000743/0.000869 for the two fixed student initializations. The original unanchored teacher gaps were materially larger in the earlier diagnostic. The fading schedule partially recovers teacher fit while retaining much of the observed stability benefit; it does not dominate every metric.

Two separate questions were tested: whether the anchored student needed more optimization, and whether releasing teacher coordinate pressure later in training recovers response fit and downstream performance. All endpoints below are individual single-model scores; means summarize runs and are not ensembles.

## Student continuation

All six fixed-anchor runs and six matched controls resumed at student epoch 16 with exact checkpoint, AdamW-moment and shuffle-state restoration. Teacher epoch 15 and keys were frozen. Student/metric learning rates were 0.0001/0.00001 through epoch 32. Primary endpoint 32; secondary 24; checkpoints 16/20/24/28/32.

| Teacher | Student epoch | Runs | Mean HOLD | Worst HOLD | Best HOLD | Mean TUNE |
|---|---:|---:|---:|---:|---:|---:|
| control | 16 | 6 | 0.576842694593 | 0.574848930508 | 0.579629846723 | 0.348825077387 |
| control | 20 | 6 | 0.576590803726 | 0.574507467141 | 0.579266718340 | 0.348854334479 |
| control | 24 | 6 | 0.576514597990 | 0.574399580654 | 0.579248127630 | 0.348763438394 |
| control | 28 | 6 | 0.576836262999 | 0.574598912512 | 0.579557191293 | 0.348635259377 |
| control | 32 | 6 | 0.576579477553 | 0.574192997576 | 0.579432060896 | 0.348650258031 |
| coordinate1 | 16 | 6 | 0.578142656941 | 0.577528730640 | 0.578873846125 | 0.349149672708 |
| coordinate1 | 20 | 6 | 0.578104317087 | 0.577565317327 | 0.578855262107 | 0.349151465318 |
| coordinate1 | 24 | 6 | 0.578247559332 | 0.577797487107 | 0.578962120916 | 0.349139588144 |
| coordinate1 | 28 | 6 | 0.578470247896 | 0.578084181229 | 0.579166096021 | 0.349031261029 |
| coordinate1 | 32 | 6 | 0.578417694679 | 0.578084282644 | 0.579131565204 | 0.349028603160 |

## Fading anchor with matched fresh training

Teacher seeds 123460/123461 crossed with student seeds 123460/123461. The constant arm keeps weight 1 for 15 epochs. The fading arm keeps weight 1 for epochs1–5, then linearly reduces it to 0.1 at epoch 15. Both arms use fresh teachers, students/GNNs and metrics; teacher budget and all other losses are identical. Student rates are 0.001 for 1–8,0.0003 for 9–16 and0.0001 for 17–32, with metric rate one tenth.

Primary student 16 isolates the teacher schedule. Secondary student 32 compares the schedules after the same continuation budget. This panel has four runs per arm; the continuation panel has six. Compare within each panel.

| Anchor schedule | Student epoch | Runs | Mean HOLD | Worst HOLD | Best HOLD | Mean TUNE |
|---|---:|---:|---:|---:|---:|---:|
| coordinate1 | 16 | 4 | 0.578241413491 | 0.577703184498 | 0.578873846125 | 0.349135546571 |
| coordinate1 | 32 | 4 | 0.578524855509 | 0.578084282644 | 0.579131565204 | 0.349018422254 |
| fade10 | 16 | 4 | 0.578428664063 | 0.577949363968 | 0.578856612551 | 0.349171044180 |
| fade10 | 32 | 4 | 0.578696585970 | 0.578265339700 | 0.579190666848 | 0.348985091493 |

| Teacher schedule | FIT retrieval correlation | Direct standardized coefficient MSE | Direct gene MSE | Final anchor weight |
|---|---:|---:|---:|---:|
| coordinate1 | 0.721536785364 | 0.683325052261 | 0.001674493309 | 1.000 |
| fade10 | 0.736194193363 | 0.668462425470 | 0.001644310076 | 0.100 |

| Anchor schedule | Student epoch | Teacher range with student123460 fixed | Teacher range with student123461 fixed |
|---|---:|---:|---:|
| coordinate1 | 16 | 0.000048745585 | 0.000237152868 |
| coordinate1 | 32 | 0.000247093424 | 0.000579367086 |
| fade10 | 16 | 0.000386777280 | 0.000284074066 |
| fade10 | 32 | 0.000742933889 | 0.000868603105 |

## Verification and interpretation limits

All 100 saved checkpoints across both panels replayed in fresh processes with maximum key/prediction/score error 0. The freshly trained constant-anchor models reproduce the independently resumed models at student 16/24/32 with maximum score/metric error 0.0. Every cloud artifact was individually hash-verified.

Both experiments use measured FIT responses, and students align only to their own response-supervised teacher. The continuation loads previously verified fresh-training checkpoints as starting weights; it does not use a rejected historical predictor as an imitation target. Fixed biological descriptors and FIT-derived preprocessing are retained. No ensembles or joint updates.

HOLD is adaptive development data and has repeatedly informed architectural choices. No best-epoch checkpoint selection was used within these panels. Two teacher seeds in the fading panel do not establish population robustness. The original frozen go-forward remains unchanged.

Two initial continuation launches stopped before any training: run 36397130387 compared new protocol metadata against a parent manifest; run 36397204154 then exposed a loop-variable shadowing bug in the same validation code. Both were corrected without changing training settings. The successful source and run below are authoritative.

| Panel | Executed source | Run | Cloud revision |
|---|---|---|---|
| [anchor_continue](anchor_continue_20260928/receipt.json) | `e7807127890cb6f8668eaed3e35cde915b9eb1c3` | [36397325900](https://github.com/pvd232/rico-rebuild/actions/runs/36397325900) | `ebcf340dcdec4a0d79988a281e36989d3b5eba0c17cd7ede2640474703c287b0` |
| [anchor_fade](anchor_fade_20260928/receipt.json) | `8cdd36cd2a20ef94e415079d8f9e6568c9d05983` | [36397380149](https://github.com/pvd232/rico-rebuild/actions/runs/36397380149) | `65b83df26816e123f974936829dbdefa0d6475cfa0dbdb4bf2da9937b2554e02` |

Exact endpoint checkpoint paths, hashes, model factories, teacher-key hashes, input provenance and verification are in the linked receipts. [Machine-readable comparison](anchor_fade_20260928/followup_comparison.json).
